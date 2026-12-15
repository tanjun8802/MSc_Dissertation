# Continuous TBTRL ablations

Imagine a learner who has found one exit. For the next exit it can bring a map, a habit of exploring widely, or both. A faster second solve alone cannot tell us which helped. Here the “map” is the whole learned actor and critic, and the habit is the initial entropy temperature $\alpha$. A separate replay study asks whether rehearsing old destinations protects earlier policies.

## Protocol

Use [sac_config](../src/tbtrl/experiments/sac_ablation.py) with one seed, layout, arm and goal order per output directory. Run sequential arms with [run_goal_stream](../src/tbtrl/experiments/goal_stream.py) so the learner and evaluator see the next goal only after the preceding task boundary. Scratch starts an independent agent for each goal. A previous goal may be evaluated without updating on it.

* Both layouts use continuous positions and actions, a 200-step episode limit and goal radius 0.5. Maze uses the original four destinations. FourRooms uses the centres of cells 0, 1, 4 and 3 from the [discrete goal list](../configs/tbtrl_fourrooms_dqn.json), counting from zero, one per room. Reverse the whole sequence for an order check. These layouts share motion dynamics, so a positive result would still leave transfer to other physics untested.
* Budget 100,000 interactions per goal by default, including 10,000 random actions. Shorter full studies must allow at least three checks at 10,000-step intervals. We train to the fixed budget even after success. A smoke run uses 24 interactions per goal, a shorter horizon, smaller networks and smaller batches. It checks the pipeline only.
* Train the current goal with 256 transitions per update. The reference draws **128 old transitions in total** from at most two prior goals, using uniform task weights and a random selection refreshed on switching goals and every 100 updates. The fourth goal is the first time three old objectives compete for two places. The goal penalties operate on the current and selected goals only.
* The [global replay buffer](../src/tbtrl/global_replay.py) has 100,000 recent and 100,000 archived slots. The newest 40% of the recent buffer are candidates for admission, subject to rebalancing. The reference allocates a separate physical group to each goal to avoid coupling admission to the learned embeddings. This design requires the number of tasks to fit the group limit, 16 here. The goal catalogue and evaluation logs grow with the task count.
* The [actor and twin critics](../src/tbtrl/models/sac.py) remain trainable. Optimisers restart at each goal and the target critics start from the online critics. The reference uses no frozen teacher. Two optional comparison arms add one. The runner saves checkpoints for evaluation and continuation.

## Which comparisons answer which questions?

| Question | Matched arms | Interpretation |
|---|---|---|
| Does previous learning help? | `scratch`, `fine-tune-reset`, `fine-tune`, `tbtrl` | Scratch starts fresh. The fine-tunes carry networks with zero old objectives and either reset or carry temperature. TBTRL adds bounded replay to the carry case. |
| Does old policy rehearsal matter? | `tbtrl`, `no-actor-replay` | Removes both the old policy loss and the old contribution to temperature tuning. Mixed feature penalties remain. |
| Does the old value target matter? | `tbtrl`, `no-critic-replay` | Sets the old TD coefficient to zero. Old batches still contribute to the actor and feature penalties. |
| Does factorising the actor help? | `no-actor-regularisers`, `mlp-actor` | Actor penalties are off in both. Both retain actor replay and identically seeded factorised critics. Parameter counts can differ. A full vanilla SAC baseline would also change the critic. |
| Does carrying temperature still help with rehearsal? | `tbtrl`, `reset` | Both use bounded replay. Only the temperature initialisation rule changes. |
| Which penalties matter? | `tbtrl`, eight `no-{actor,critic}-{covariance,separation,phi,psi}` arms, `no-regularisers` | Drop one coefficient at a time, then all eight. A weak single drop can still hide interactions. |

### Which transitions are valid decisions?

An action can be valid on a trip to one exit even though the agent would already have finished at another. Ordinary resets exclude the current destination. Explicit diagnostic starts are preserved. With goal-independent dynamics we recompute reward and termination for the selected goal $g$ using the recorded transition. For its source state $s_i$, define

$$
m_i=\mathbf 1\{\lVert s_i-g\rVert_2>0.5\},\qquad
M_g(\ell)=\frac{\sum_i m_i\ell_i}{\max(1,\sum_i m_i)}.
$$

An all-invalid batch contributes zero to its decision losses. There is no resampling. The mixed feature penalties still see the sampled states. The four arms separate source masking from archive sharing.

| Archive | Mask on | Mask off |
|---|---|---|
| Separate groups | `tbtrl` | `unmasked` |
| Similarity-based sharing | `similarity` | `similarity-unmasked` |

The first row is a negative control. With live starts and separate groups every transition should come from a valid decision for its own goal. The second row can expose invalid relabelled decisions if the archive actually shares transitions. Inspect the saved group assignments before attributing an effect to sharing. Without any invalid rows the mask has no effect by construction.

## Objectives and regularisers

The [trainer](../src/tbtrl/training/sac.py) adapts [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html) with [automatic temperature adjustment](https://arxiv.org/abs/1812.05905). For each goal it uses independent $Q_j=\phi_j(s,a)^\top\psi_j(g)$ and a next action $a'$ sampled from the current policy. The terminal indicator $D_g$ refers to the next state reaching the goal. Time limits allow bootstrapping.

$$
y_g=\operatorname{clip}_{[-10,10]}\left[r_g+0.98(1-D_g)
\left(\min_j Q_j^-(s',a',g)-\alpha\log\pi(a'\mid s',g)\right)\right].
$$

Each critic minimises $M_g((Q_j-y_g)^2)$. For a newly sampled policy action $a$, the actor minimises $M_g(\alpha\log\pi(a\mid s,g)-\min_j Q_j(s,a,g))$. Each branch adds its current loss, a weighted mean of the selected old losses, and its own penalties. The old-loss weights are 0.05 for each critic and 1 for the actor. Temperature tuning uses the actor's relative task weights, normalised to sum to one. The target clipping is an experimental stabiliser and can bias value estimates.

The full reference applies the following to the actor and critics separately.

* Radius penalties use $0.003\,\mathbb E[(\lVert x\rVert_2-2)_+]$ for each of $\phi$ and $\psi$. Embeddings inside the ball are free. Large vectors pay a linear cost and are never projected.
* Goal separation uses $10^{-5}\,\mathbb E[(\cos(\psi_i,\psi_j)-0.85)_+]$ over distinct active goals. With one active goal the term vanishes. This discourages near-identical directions but cannot establish that task distance reflects transfer utility.
* The code's `sigreg_coef` weights a **covariance penalty**. For centred feature rows $Z$, $C=Z^\top Z/(n-1+10^{-6})$. The full-scale term is $\lambda\lVert C-I\rVert_F^2/d$ with $\lambda=10^{-5}$ and $d=16$. The actor averages separate estimates for each action's mean and log standard deviation factors. Matching second moments alone cannot establish Gaussianity or useful transfer.

### Testing the actor covariance scale

If a random vector stayed inside radius $R$ then $\operatorname{tr}\operatorname{Cov}(X)=\mathbb E\lVert X\rVert^2-\lVert\mathbb E X\rVert^2\le R^2$. Identity covariance in 16 dimensions requires trace 16, while radius 2 gives a population bound of 4. The actual penalty is soft, so the optimiser can trade off these competing objectives.

`scaled-actor-covariance` tests $v=R^2/(2d)=0.125$ on the actor alone. Reserving half the squared radius for variance is a hypothesis. The [actor regulariser](../src/tbtrl/training/actor.py) works on $X/\sqrt v$. To hold the coefficient in the original coordinates fixed, the study sets its multiplier to $\lambda v^2$.

$$
\frac{\lambda v^2}{d}\lVert C/v-I\rVert_F^2
=\frac{\lambda}{d}\lVert C-vI\rVert_F^2.
$$

Without compensation the raw-coordinate coefficient would increase by $1/v^2=64$. The [regression test](../tests/test_sac_ablation.py) checks the weighted value and actor gradients against this direct expression.

## Separating network transfer from temperature transfer

Use the second goal as a prespecified comparison. Both transfer runs have zero replay. `temperature_pair(config, source)` reads the first `fine-tune` checkpoint and generates two fresh, single-goal scratch configurations. For a base seed of 42 both fresh agents and the second sequential task train with seed 43. The carried scalar is the previous final $\alpha$, even if the first goal failed. All four continue automatic temperature tuning.

| Networks entering goal two | Reset $\alpha=0.1$ | Previous $\alpha$ |
|---|---|---|
| Fresh | `pair_root/reset` | `pair_root/carried` |
| Transferred | `fine-tune-reset` | `fine-tune` |

Pass the fine-tune configuration, carry directory, reset directory and fresh parent directory to `verify_temperature_cross`. It checks metadata, visible goals, effective temperatures, zero replay, matching first-task network tensors, acquisition grids, thresholds and matching pre-update evaluations within each row. Reject mixed sources and failed checks. The main `scratch` arm alone cannot supply both fresh cells.

For a higher-is-better score $S$, such as mean success across scheduled acquisition checks, estimate the network benefit at each initial temperature as $\Delta(a)=S_{\rm transferred,a}-S_{\rm fresh,a}$. The interaction $\Delta(\text{carried})-\Delta(\text{reset})$ measures how strongly that benefit changes with the starting temperature. This estimates transfer of the actor and critic together. Isolating $\phi$ would need another intervention.

Compare `success_curve` across all four cells. Its seeds use the effective training seed and step. The fresh run reindexes goal two as task zero, so the sampled post-run evaluations and transfer probes use different start seeds across rows. Compare those probes only within a row, or re-evaluate all policies from identical non-goal starts.

## Matched architecture, covariance and policy checks

The `backbone` group compares `no-regularisers` (factorised actor and critics), `mlp-policy` (MLP actor), `mlp-critic` (MLP twins), and `mlp-sac` (both MLP). All four remove the eight factor penalties, use per-goal groups and uniform random selection. For MLP critics the logged geometry describes input coordinates. It does not determine random selection. The separate `mlp-actor` arm keeps the factorised critic penalties on. Parameter counts differ.

The `covariance` group crosses the actor change above with a direct critic target $v=2^2/(2\cdot16)=0.125$. The critic uses the raw covariance penalty, so the coefficient stays unchanged. Actor and critic targets change separately and together. Removing each covariance term is a separate test.

The `continual` group crosses the old actor objective on or off with an optional cloning term. Only `policy-kl` and `replay-kl` copy the incoming actor at a switch into one frozen teacher. The former removes the old SAC actor objective. The latter keeps it. Both keep critic rehearsal and charge for one additional actor during training. On each selected old task the added term is $0.01 M_g[D_{\rm KL}(\pi_{\rm in}\Vert\pi)]$, averaged over selected tasks. Both policies use the same invertible tanh transform, so their Jacobians cancel in the density ratio. The analytic KL of their diagonal Gaussians therefore gives the same quantity in exact arithmetic. The teacher can inherit past errors and cannot restore a policy already forgotten.

This is a control inspired by behavioural cloning in [ClonEx-SAC](https://proceedings.neurips.cc/paper_files/paper/2022/file/2938ad0434a6506b125d8adaff084a4a-Paper-Conference.pdf). It has a single incoming teacher, no per-task output heads, and no exploration procedure that chooses among prior actors. It is not a replication of ClonEx-SAC or RECALL.

## Reporting

Pair arms by layout, order and seed. For acquisition, report the success curve, the fraction reaching three consecutive 8/8 checks, and steps capped at the horizon with failures retained. For retention, compare each prior goal immediately after its own training with the same goal after later tasks, before any recovery updates. Report initial competence alongside changes so a consistently unsuccessful agent cannot appear to be a strong retainer. Use matched non-goal cell centres for exhaustive start checks when available.

Treat seeds as replicates and keep orders paired within seed. Episodes and goals from one learned policy are dependent. A single seed, a smoke run, or a favourable result on one layout is insufficient evidence of generality. Keep training interactions, gradient work, evaluation time and wall time separate.
