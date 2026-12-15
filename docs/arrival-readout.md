# Can a past move tell us which goal vector to use?

Imagine a maze where the new destination is a bakery. You have never been asked to reach it before. But on the way to school you once walked into the bakery from the north, and on the way home you entered from the west. The model can look at the **last move** in each of those records. If both moves point to the same place in feature space, their average may identify the destination better than its street address alone.

We test this in the projected discrete Maze study. A task is a cell, the address is known when the task arrives and the observation contains the cell coordinates. Prior training required no labels for future tasks. An untrained destination can be a familiar state. This distinction matters for claims about exploration.

## Compute a code from previous arrivals

Retrieve the distinct observed moves \(D_g=\{(s,a):s\ne g,\ s'=g\}\) from the physical groups of global replay. Exclude the recent window. Ignore old goal IDs, rewards, terminations and duplicate moves. With the current network compute

\[
   w_g=|D_g|^{-1}\sum_{(s,a)\in D_g}\phi(s,a),
   \qquad a(s)=\arg\max_b\phi(s,b)^\top w_g.
\]

When the set is empty use \(\psi(g)\). Keep one vector for the entire route. The mean is unnormalised and neither network is updated. The control labelled *blend* uses \((w_g+\psi(g))/2\). The *one arrival* control averages policy performance over the possible single moves. It is different from acting on their average code.

One pass over \(B\) stored transitions can retrieve the matching arrivals. The audit implementation validates determinism and sorts distinct rows with NumPy, costing up to \(O(B\log B)\) time and \(O(B)\) temporary storage. It reuses the resulting table across queries. A Maze cell has at most four incoming moves, so each code takes at most four state-action encodings after retrieval. No graph or Bellman labels enter this code. The independent evaluator enumerates every start and uses the simulator to check choices and routes. Its cost is separate. The resulting statistics measure success with archive access. Training time, time to a threshold and behavior when a requested object has never been encountered remain separate questions.

### Why can this work?

Here \(Q_g(s,a)=\phi(s,a)^\top\psi(g)\), and the two norms are bounded above by 1. A legal move into the goal has return 1. An exact prediction requires equality in Cauchy–Schwarz, hence both factors have norm 1 and coincide. This argument does not require normalising points already inside the ball.

If the mean shortfall across recorded arrivals is \(\bar e=1-w_g^\top\psi(g)\), then convexity gives

\[
 \|w_g-\psi(g)\|^2 \leq \frac{1}{|D_g|}\sum_{(s,a)\in D_g}
 \|\phi(s,a)-\psi(g)\|^2 \leq 2\bar e.
\]

Every score changes by at most \(\sqrt{2\bar e}\). A unique greedy action with gap greater than \(2\sqrt{2\bar e}\) survives the change. At zero error the policies are identical. **Any advantage therefore relies on approximation error**. The inequality gives no preference between the two codes. For a new destination the terminal reward may never have been fitted. Stochastic moves, a nonsaturating reward, soft norm penalties, advantage learning and SAC require separate reasoning.

## Retrospective results

Each number averages success over 51 non-goal starts, then destinations, then seeds. Use the seeds as units of replication. The historical suite used seeds 42, 123 and 456, the canonical selector suite used 123 and 456. Both used the same maze and goal order. Their evaluation included bulk goal disclosure. Only the 12 training goals fed optimisation. The two suites overlap and should be read separately.

| Historical model | 40 untrained, direct | One arrival | Mean arrival | Equal blend | 11 old, direct | Mean arrival | Equal blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuning | 15.16% | 8.32% | 15.78% | 17.88% | 17.11% | 15.57% | 20.68% |
| Random K=4 | 43.02% | 43.10% | 61.06% | 62.17% | 71.36% | 68.69% | 75.46% |
| Basis K=4 | 27.97% | 37.79% | 54.30% | 43.33% | 57.46% | 76.35% | 68.98% |

Random replay gained 18.63, 20.10 and 15.39 percentage points on the 40 untrained destinations. Basis gained 33.14, 22.84 and 22.99 points. For random, the nearest trained address gave 41.60%, arrivals to that nearest address 37.30%, the average of four outgoing features at the requested goal 29.30%, the mean over all moves 8.19% and fresh-network arrival features 4.87%. This last control also uses a fresh scoring network.

| Canonical order of sampled tasks | Untrained direct | Mean arrival | Equal blend | Prior direct | Mean arrival | Equal blend |
|---|---:|---:|---:|---:|---:|---:|
| Random | 40.86% | 60.54% | 60.78% | 70.77% | 74.33% | 78.97% |
| Balanced | 44.90% | 61.40% | 63.21% | 75.40% | 70.23% | 79.68% |
| Contrast | 43.14% | 57.28% | 62.57% | 70.32% | 67.56% | 73.26% |
| Basis | 38.48% | 49.36% | 49.53% | 60.61% | 65.69% | 68.27% |

The untrained-goal gain was positive for all eight selector and seed combinations. Earlier goals were mixed. Even with direct access to recorded arrivals, failure is common. Compare to [planning from the archive](archive-transfer.md) and [a privileged capacity test](factor-drift.md) before attributing the result to representation quality alone.

**A simple planner wins here.** Every historical and canonical archive contained all 108 directed moves between distinct cells. This was verified by comparing the sorted transition triples with the simulator. Reverse breadth-first search from the requested destination, following only recorded directed moves, reached the requested goal on **100%** of starts across all 867 queries. Failed lookups count as failures. The longest shortest path takes 20 moves against a horizon of 100. Searching and storing a predecessor table costs linear time and space in the observed graph. The representation gives a compact scoring rule after retrieval, but this experiment cannot support a claim of outperforming planning or transferring to unexplored territory.

### What happens with fewer examples?

Every requested cell had one to three distinct arrivals. To test query-time dependence, retain each distinct move independently with probability \(p\). For \(n\) arrivals enumerate all subsets and compute mean success \(S_k\) at each size. The empty subset uses the direct code. Expected success is

\[
 S(p)=\sum_{k=0}^{n}\binom nk p^k(1-p)^{n-k} S_k.
\]

At \(p=0.5\) the chance of missing all arrivals averaged 24.7% on untrained goals. Random and basis reached 47.73% and 39.77% on the historical suite. Fine-tuning fell to 11.76%. Seven of eight canonical comparisons improved, while one basis seed lost 0.7 points. The model itself had already trained with full replay. A sparse archive throughout training could behave differently.

## How much geometry can the two factors express?

For the connected, undirected Maze graph let \(d(x,g)\) denote shortest path length. The discount is \(\gamma=0.99\), moves pay zero, a wall gives \(c=-0.1\), terminal arrival pays 1 and training bootstraps through time limits. For each **non-goal source** \(s\) and successor \(x\),

\[
 Q_g^*(s,a)=\gamma^{d(x,g)}+c\,\mathbf1\{x=s\}.
\]

This equals 1 on arrival. Otherwise the remaining route gives a discounted terminal reward, plus the immediate wall cost if applicable. The audit checks this identity against value iteration on real environment transitions for all 52 destinations. Terminal-source rows are omitted because there is no decision there.

**Constraint on task codes.** For any pair of targets \(x,g\), consider a move into \(x\) whose source is different from \(g\). Its feature equals \(\psi(x)\) at exact fit. Its score for goal \(g\) therefore requires

\[
 K_{xg}=\psi(x)^\top\psi(g)=\gamma^{d(x,g)}.
\]

If \(x\) has only neighbour \(g\), use a move into \(g\) from a third vertex and symmetry. Such a neighbour exists in a connected graph of at least three vertices. The diagonal is one. The required Gram matrix must be positive semidefinite (PSD) with rank at most the feature dimension.

**Remaining rows.** A wall or a move to a non-target state still needs scores \(q\) for all targets except its source. Let \(I\) be those targets. For row-wise task vectors \(W_I\), the equation \(W_I z=q\) has a solution exactly when \(q\) lies in the range of \(K_{II}=W_I W_I^\top\). The least squared norm is \(q^\top K_{II}^{+}q\), by the minimum-norm pseudoinverse solution. It must be at most 1. Together with the Gram test these conditions suffice for independent, freely chosen vectors on a finite graph. A neural encoder can impose further restrictions.

* On this particular ordering the first nine goals admit exact assignments. The tenth is the first failed prefix. For the full 12, the required matrix is PSD, rank 12, smallest eigenvalue 0.002708. Yet 17 moving rows exceed radius 1, with maximum required norm 1.024447. A constructive test fits all active scores with that larger feature radius and goal radius 1. This upper bound on a sufficient radius need not be minimal once the saturation constraint is relaxed.
* For all 52 destinations together the required matrix has minimum eigenvalue −0.044666. More dimensions alone cannot fit it exactly. This does not preclude a policy with every action optimal.

**Quantifying the mismatch.** If every score error is at most \(\epsilon\le1\), the arrival bound implies that the true Gram entries differ from \(K\) by at most \(\delta=\epsilon+\sqrt{2\epsilon}\). The diagonal follows from \(\|\psi\|\ge1-\epsilon\). Discard negative eigenvalues and excess positive eigenvalues to obtain the closest PSD matrix of the allowed rank in Frobenius norm. If the discarded norm is \(E\) for \(m\) goals, \(E\le m\delta\), so \(\epsilon\ge(\sqrt{1+2E/m}-1)^2/2\). A second test appends one score row and its transpose with a unit diagonal to the corresponding submatrix. The real feature Gram can be padded to diagonal one while retaining PSD. A negative eigenvalue \(\lambda\) of this target block with eigenvector \(v\) of unit length requires \(\delta\|v\|_1^2\ge-\lambda\). The lower bounds on worst-case error are tiny, about \(1.36\times10^{-7}\) for 12 and \(8.85\times10^{-7}\) for 52 at dimension 16.

### Should we push nearby goals apart?

The historical penalty is \(0.04\,\mathrm{mean}[(\cos(\psi_i,\psi_j)-0.7)_+^2]\) over the active goals. For the 12 training cells the required pairwise dots range from 0.83451 to 0.98010. If even one pair were actually separated to cosine \(c_0=0.7\) or below, the feature of a shared incoming move would need to approximate two scores \(1,k\), where \(k\ge0.83451\). For any weight \(a\in[0,1]\), its dot product with the weighted task vectors satisfies

\[
 a+(1-a)k-\epsilon
 \le \sqrt{a^2+(1-a)^2+2c_0 a(1-a)} .
\]

Maximising the resulting lower bound over \(a\) for \(k>c_0\) gives
\[
 \epsilon\ge\frac{1+k}{2}
 -\sqrt{\frac{1+c_0}{2}\left(1-\frac{(1-k)^2}{2(1-c_0)}\right)}.
\]

The smallest bound here is **0.01659**. To see tightness for the two scores alone, take task vectors \((A,\pm B)\) with \(A^2=(1+c_0)/2\) and \(B^2=(1-c_0)/2\). The feature \((\sqrt{1-y^2},y)\) with \(y=(1-k)/(2B)\) has equal shortfall on the two scores. The tests independently maximise on a grid. This is a **conditional** conflict. The loss is soft, and a loss that worsens value calibration might still improve a policy. Test removal in a matched experiment.

The condition occurs in the saved checkpoints. Of 66 pairs at the end of each historical run, random replay had 20, 23 and 24 direct-code cosines at or below 0.7 across the three seeds. Basis had 4, 3 and 2. Fine-tuning had zero, but its mean cosine exceeded 0.998 in every seed, so it barely distinguished the destinations by direction. These are final all-pair diagnostics. Only selected pairs incur the penalty during a bounded update.

### Is similarity actually organised by the maze?

For the 780 pairs among 40 untrained destinations, compare the raw dot products with \(\gamma^d\), and compare negative dot products with distances using Spearman correlation with midranks. Values are averages over historical training seeds. Squared coordinate distance alone scores 0.824.

| Learner | Direct RMSE | Arrival RMSE | Direct rank | Arrival rank |
|---|---:|---:|---:|---:|
| Random | 0.215 | 0.025 | 0.624 | 0.882 |
| Basis | 0.150 | 0.022 | 0.668 | 0.880 |
| Fine-tuning | 0.088 | 0.105 | 0.228 | 0.383 |

Geometry, task ordering and action quality are different. Fine-tuning can have a small absolute dot-product error while failing to order tasks well. A common shift of all action scores cannot change a greedy decision. Positive rescaling can preserve every action while changing the dots.

## Reproduction and positioning

Use sections 3–5 of the [Maze notebook](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb). The [readout](../scripts/probe_terminal_readout.py) saves query rows, per-seed summaries, route plots and exact thinning curves. The [geometry script](../scripts/audit_goal_kernel.py) writes the spectra summary, comparisons, matrices and heat map. Use only trusted local checkpoints. The [prospective study](../scripts/run_arrival_study.py) saves distinct moves from each prefix **before** the first action of the next task and verifies that the weights match. Old mixed buffers cannot reconstruct that prefix from the final archive alone.

Related ideas include [goal-conditioned value functions](https://proceedings.mlr.press/v37/schaul15.pdf), [reward-weighted forward–backward representations](https://arxiv.org/html/2103.07945v3#S3), [contrastive goal-conditioned scores](https://arxiv.org/html/2206.07568v2#S4.SS2) and [averaging embeddings for reward inference](https://arxiv.org/html/2407.13887v2#S3.SS2). Here the candidate comes from recorded terminal moves in the same critic used for action selection. The saturation argument and the tests above are specific to this reward model. Neither priority nor superiority over those methods has been established.
