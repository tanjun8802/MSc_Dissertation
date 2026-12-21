# Which comparisons test transfer in TBTRL?

This is a study protocol and mathematical specification. It contains no performance results or ranking. The papers below cover different observation, task and resource assumptions. A published score in any of those settings cannot establish how well a method would work here.

## First comparison on Maze and FourRooms

Imagine walking through a corridor with rooms A, B and C. Yesterday the prize was in B. Today it is in C. The route through B is still useful, but yesterday's instruction to stop in B is wrong today. This separates three questions.

1. **Acquisition.** Does a learner reach a new goal with fewer interactions than scratch and sequential fine-tuning? Compare fixed-budget learning curves and the fraction reaching a prespecified threshold. Show censored tasks alongside time-to-threshold.
2. **Retention.** Before any further training, can the agent still reach yesterday's goal? Compare the change in exhaustive success from its acquisition boundary to the final boundary. Report initial and final levels too. A consistently unsuccessful agent can have zero forgetting.
3. **Recovery.** Starting from a copy of that final boundary, how much additional experience restores success? Keep this intervention separate from the training stream. Report missing recovery measurements as unavailable.

Pair by layout, task order and seed. Match observations, rewards, start distribution, horizon, discount, interaction budget and evaluation cadence. Disable early stopping for fixed-budget comparisons. Use the same revealed goals, with no future goal training or evaluation. Aggregate paired differences by independent run, since tasks and starting cells within a run are correlated. Track wall time, optimizer updates, extra environment calls, per-task storage and peak memory separately.

| Local comparison | What can transfer | Extra information or cost |
|---|---|---|
| TBTRL vs scratch, sequential fine-tuning and matched replay | Learned action values and representation | Match replay capacity and historical objectives per step. Include random selection at the same K. |
| [Tabular SF with and without GPI](sf-control.md) | Previously observed transitions and policy reuse via generalized policy improvement | Known reward features and weights, saved policies, goal-specific policy evaluation. Report as a privileged control. |
| [Online Spectral-SF adaptation](../src/tbtrl/experiments/spectral_sf.py) | Shared graph basis and a warm-started reward predictor | Exact cell identity, deterministic transitions, known stopping rule and one learned reward vector per revealed goal. |

## Online Spectral-SF with goal-dependent stopping

The reference is [Côté-Gauthier, Precup and Prémont-Schwarz, November 2026 preprint, §§2–4 and Appendix B](https://arxiv.org/html/2611.26504v1). Their online agent uses observed state-action pairs, a spectral basis and a reward vector carried across switches in a two-goal experiment. Their offline agent has a separate random walk and pretrained encoder. We use the online construction. The goal-dependent projection and retention readouts below are local adaptations. No official implementation of this paper was verified.

**Observed graph.** For each cell in which the learner has acted, include all four actions as nodes. Record a directed binary link from $z=(s,a)$ to $z'=(s',a')$ only when these moves occur consecutively in training. Never link across resets or evaluation episodes. Store the observed destination of each action separately. For rows with no successor action, temporarily connect to all actions at the same cell for the eigensolve. These placeholders never count as observations. Omitted cells have zero features.

On active nodes let $W$ include these temporary links, $A=W+W^\top$, $D=\operatorname{diag}(A\mathbf 1)$ and $P=D^{-1}A$. Take the leading $d=\min(128,m)$ eigenpairs $(U,\Lambda)$ of $D^{-1/2}AD^{-1/2}$ for $m$ active nodes. Setting $\Phi=D^{-1/2}U$ gives $\Phi^\top D\Phi=I$ and $P\Phi=\Phi\Lambda$. This reversible walk can follow edges backwards. It approximates a reference walk and differs from the true controlled dynamics.

**Stopping.** In the corridor, a move into B earns its immediate reward in both tasks. Only the C task can continue from B. Set $(M_g)_{zz}=0$ if the observed destination of $z$ equals the revealed goal $g$, and 1 otherwise. Unknown destinations remain unmasked. Time limits break the trajectory without declaring a terminal action. For a fitted reward $\hat r_g=\Phi w_g$ and predicted values $q_g=\Phi b_g$, impose orthogonality of the Bellman residual to the basis.

$$
\begin{aligned}
0 &= \Phi^\top D(q_g-\hat r_g-\gamma M_gPq_g),\\
C_g &= \Phi^\top D M_g\Phi
     = I-\Phi_{\rm terminal}^\top D_{\rm terminal}\Phi_{\rm terminal},\\
(I-\gamma C_g\Lambda)b_g &= w_g,\\
q_g &= \underbrace{\Phi(I-\gamma C_g\Lambda)^{-1}}_{\Psi_g}w_g .
\end{aligned}
$$

Since $0\preceq C_g\preceq I$ and the reversible stochastic matrix has $|\lambda_i|\le1$, the spectral norm of $\gamma C_g\Lambda$ is at most $\gamma<1$. The linear system is invertible. With no stopping, column $i$ scales by $1/(1-\gamma\lambda_i)$ as in the paper. Full rank solves the stopped **surrogate** walk exactly for the fitted reward. Truncation guarantees only a projected residual of zero. Even terminal predictions can be approximate. Neither case proves greedy optimality in a maze with wall penalties.

**Training and retention.** Use one CPU NumPy Adam update on each eligible transition after basis construction. Minimize $(\Phi_z w_g-r)^2/2+0.001\|w_g\|^2/2$ with learning rate 0.003. Select actions greedily from $\Psi_g w_g$ with the configured per-task epsilon schedule. Before the first basis, greedy ties select action zero. For a budget $H$, build after $\min(5000,\max(1,\lfloor H/4\rfloor))$ steps. Refresh a changed graph every $\min(1000,\max(1,\lfloor H/8\rfloor))$ steps and at boundaries. After the first build, a previously absent source cell triggers an immediate refresh so its first reward has a feature row. Update the stopping correction when a new terminal destination is observed.

Initialize the first predictor at zero and later ones from their predecessor. Keep separate readouts for old tasks. At each rebuild use $w_{\rm new}=\Phi_{\rm new}^\top D_{\rm new}\Phi_{\rm old}w_{\rm old}$ for each readout, with zero padding. This minimizes the squared change in predicted rewards weighted by the new degrees, since the new basis is degree-orthonormal. It handles sign changes and rotations but can lose discarded directions. Reset Adam at task changes and rebuilds. These choices differ from the paper's sign alignment, single readout and uninterrupted exploration schedule.

**Resource limits and checks.** For $n$ possible cell-action pairs and $T$ seen tasks, persistent arrays cost $O(n^2+nd+Td)$. A dense refresh costs $O(m^3+Tnd)$ and a stopped solve costs up to $O(d^3+nd^2)$ per goal. The stored table and active feature byte counts exclude temporary matrices, optimizer state and evaluation overhead. Use a single seed per output directory. [Tests](../tests/test_spectral_sf.py) compare full rank against independent Bellman iteration, check the projected residual at reduced rank, and exercise readout transfer, observed links, prefix visibility and continuation on both layouts. Four-goal smoke checks establish execution properties only.

## Research context and implementation status

| Candidate and primary source | Experiment and fairness check |
|---|---|
| [Universal Successor Features, Ma et al.](https://arxiv.org/pdf/2001.04025) | The DQN `usf` panel compares K4 and fine-tuning. Both predict a goal-conditioned successor vector. We add immediate reward regression on learned transition features. [Equations and differences](ablation-study.md#universal-successor-features). |
| [Universal Successor Feature Approximators, Borsa et al.](https://arxiv.org/abs/1812.07626) | A separate policy code with GPI would need to account for changing termination. The neural USF control uses one greedy continuation conditioned on the revealed goal. The [tabular GPI control](sf-control.md) explicitly re-evaluates past policies. |
| [SimpleSF, NeurIPS 2024, §4](https://proceedings.neurips.cc/paper_files/paper/2024/file/597254dc45be8c166d3ccf0ba2d56325-Paper-Conference.pdf) · [code](https://github.com/raymondchua/simple_successor_features) | Implemented as a coordinate-based control with stopped gradients. Use the optional zero-wall setting in the [ablation panels](ablation-study.md) to remove next-state ambiguity. |
| [Full-gradient SFRQL, November 2026 preprint](https://arxiv.org/html/2604.00686v2) · [code](https://github.com/RitishShrirao/Full-Gradient-Successor-Feature-Representations) | Compare full and semi-gradients at matched task sampling. Charge for the growing policy bank and GPI. The paper's randomized task sampling convergence result does not establish convergence for an ordered stream. |
| [Fast and Slow SF, ICML 2026](https://proceedings.mlr.press/v306/chua26a.html) · [MuJoCo code](https://github.com/raymondchua/multi-timescale-successor-features-mujoco) | The DQN `continual` panel compares Simple SF with and without [eight slow copies](ablation-study.md#simple-sf-and-consolidation) at both replay budgets. Our schedule follows Appendix B with sudden goal changes. The original work studies gradual drift. |
| [ClonEx-SAC, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/2938ad0434a6506b125d8adaff084a4a-Paper-Conference.pdf) and [RECALL](https://arxiv.org/abs/2311.11557) · [RECALL code](https://github.com/Sweety-dm/RECALL) | Our optional single-teacher KL control isolates one mechanism. Neither full published procedure has been reproduced. Count exploration used to choose prior policies and data saved for cloning. Separate the effects of target normalization and distillation. |
| [Contrastive goal-conditioned RL, NeurIPS 2022](https://arxiv.org/html/2206.07568v2) · [code](https://github.com/google-research/google-research/blob/master/contrastive_rl/README.md) | Test a representation learned by predicting future states. Report unrestricted future-state relabeling separately because it expands the training goal distribution. |

Before interpreting a boundary-only retention curve, measure a fixed subset of old tasks partway through later training. A sharp loss followed by recovery can disappear from the boundary average. [Pusch et al., November 2026 preprint](https://arxiv.org/abs/2611.26252) study a related stability gap under observation changes. Their setting differs from changing goals.
