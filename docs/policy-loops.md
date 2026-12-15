# What survives when the agent starts walking in circles?

Imagine two adjacent squares. On the left, the critic prefers right over up by 0.08. On the right, it prefers left over up by 0.01. The agent walks back and forth. When it first comes back to the left, let it go right once more, try up on the right, then return to its usual policy. If this works, the current scores still contain useful information about a way out. Whether the original route survived training is a separate question.

The [Maze notebook](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb) reports ordinary greedy performance first. The intervention is a different, history-dependent evaluation policy using the same weights. It leaves training, task selection, replay and the original step budget untouched. It cannot be counted as an improvement to the trained greedy policy.

## Why one different action is safe for this particular metric

Fix a goal, deterministic stationary policy \(\pi\), time-independent deterministic dynamics \(F\), complete Markov observations and an absorbing goal. Suppose a nonterminal state appears at times \(u<v\) before the episode ends. The next states at both times agree because both equal \(F(s_u,\pi(s_u))\). Repeating the argument shows that the future path under \(\pi\) repeats the same nonterminal segment of length \(v-u\). It cannot reach the goal. Truncating the episode shortens this path.

A policy that first deviates only after observing such a repeat therefore satisfies, for **each start** and the same horizon \(H\),

\[
\mathbf 1\{\text{modified policy reaches the goal by }H\}
\ \geq\ \mathbf 1\{\pi\text{ reaches the goal by }H\}.
\]

Every original success follows exactly the original actions. No improvement in return is guaranteed. Even success can stay unchanged. If the two highest-ranked actions both hit a wall and only the third reaches the goal, the runner-up cannot rescue that start. The argument fails with noisy moves, ambiguous observations, time-dependent dynamics or a stochastic base policy. In particular, equality after rounding two distinct positions is insufficient.

## Discrete test

Keep the two most recent observations and their action scores. On a repeat of length one or two, let \(a_i\) and \(b_i\) be the highest and second-highest scoring actions at loop position \(i\), numbered in traversal order from the current state. Choose the earliest minimiser of

\[
j=\arg\min_i \big[Q_g(s_i,a_i)-Q_g(s_i,b_i)\big].
\]

Wait \(j\) steps, try \(b_j\) once, then follow the original greedy rule. Action ties use the smallest index. A small gap means that the critic ranks two actions closely. It does not estimate calibrated uncertainty. The online rule needs no environment map, archived teacher, per-task cache or new goal input. It retains a constant amount of episode history and adds no network calls. On an accelerator, at most two action-score vectors move to the CPU at detection.

The offline simulator uses the actual transition table to check each choice. Let \(t\) be the elapsed step count at detection and \(D(x)\) the remaining greedy distance from state \(x\) to the destination, infinite if it loops. Trying alternative \(b\) at position \(i\) succeeds exactly when

\[
t+i+1+D(F(s_i,b))\le H.
\]

This counts travelling back to the chosen cell. If the time limit expires while waiting the episode fails. A uniform alternative means a uniform loop position and then a uniform non-greedy action. The runner-up control randomises only the position. The oracle knows whether each allowed deviation succeeds. The controls use exact expectations, so counts can be fractional. These are additional simulator calculations for analysis.

### Matched workloads

The [matched selector comparison](decision-replay.md) covers two CPU seeds, 123 and 456. There are 561 old-goal starts per seed and selector, 11 earlier tasks with 51 starts each. Every endpoint was also executed using the actual network and environment, checking all 8,976 per-start successes and both mean episode lengths for each goal. The starts share models, corridors and task order. Only two independently trained seeds are represented.

| Selector | Successful at every checkpoint since acquisition | Greedy at end | Uniform alternative | Runner-up at uniform position | Runner-up at minimum gap | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| Random | 480 | 794 | 840.67 | 931.5 | 947 | 989 |
| Balanced | 572 | 846 | 871.50 | 914.5 | 929 | 971 |
| Contrast | 515 | 789 | 810.67 | 852.0 | 875 | 896 |
| Basis | 344 | 680 | 711.67 | 775.0 | 843 | 866 |

Each row totals 1,122 possible successes. Of 3,109 greedy successes across conditions, 1,911 were successful at every observed boundary, 1,149 were initially successful and recovered after a loss, and 49 first succeeded after acquisition. Within-task fluctuations are unobserved. Of 1,379 final failures, 103 entered self-loops and 1,276 entered two-state loops. For 1,304 failed starts the entire loop's greedy edges were in that goal's assigned replay group. All were in the pooled archive. Their presence says little about how often they were sampled or how accurate the targets were. Many starts can enter the same loop.

The minimum-gap policy added 485 successes. The per-seed additions were 59 and 94 for random, 43 and 40 for balanced, 59 and 27 for contrast, and 59 and 104 for basis. This comparison is exploratory. Route-level significance tests would overstate the evidence.

### Can a new goal use those scores?

The separate [fixed-budget archive study](archive-transfer.md) provides three final networks per method. Each of the 40 untrained cells is queried independently from 51 non-goal cells without training or Bellman backups. The environment always evaluates the requested destination, even when the critic receives a copied goal. All 1,800 query-level greedy counts, including controls, match the original zero-backup audit.

| Training method | Requested, greedy | Uniform alternative | Runner-up at uniform position | Runner-up at minimum gap | Nearest coordinate with same rule |
|---|---:|---:|---:|---:|---:|
| Random K=4 | 43.02% | 47.87% | 54.78% | 62.22% | 56.14% |
| Basis K=4 | 27.97% | 31.72% | 36.84% | 38.76% | 46.13% |
| Fine-tuning | 15.16% | 16.04% | 16.67% | 16.65% | 17.06% |

For random replay, using the smaller gap rather than a uniform position added 10.54, 6.62 and 5.17 percentage points with the requested descriptor. The effect was smaller for basis and absent for fine-tuning. This makes the rankings worth measuring. The result does not isolate \(\phi\), demonstrate a generally useful task metric or establish faster learning.

## Continuous Maze

A continuous actor has no natural second-best action. First check whether the stopping mechanism has any analogue. Run the deterministic mean-action policy of each historical temperature-carry SAC network on all 51 non-goal cell centres for each of the nine earlier goals, for at most 200 steps. Compare exact float32 observations with at least one remaining action. The recorded start masks, lengths and mean returns were reproduced. These historical actors used per-task replay. They are a separate population from the bounded DQN experiment.

| Seed | Successes / 459 | Fixed points | Blocked by a wall | Substep lost to rounding | Two-step cycles | No exact repeat |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 134 | 325 | 317 | 8 | 0 | 0 |
| 43 | 127 | 316 | 294 | 22 | 6 | 10 |

Blocked and rounding columns partition fixed points. The [Maze transition](../src/tbtrl/environments/maze.py) attempts five axis-wise substeps of \(0.35a/5\) per action. Each coordinate moves monotonically within the step. At an exact fixed point any representable change in an axis must have been blocked. If neither change survives float32 addition, class it as rounding. Median action norms at fixed points were 0.963 and 0.889. The ten remaining failures moved within a bounding box with diagonal smaller than 0.5 over the final 20 steps. They carry no exact cycle guarantee. No failed trajectory earned as much as the terminal bonus of 1 in either raw or discounted return with training discount 0.98.

At the first fixed point, take one of eight equally spaced unit vectors, then resume the actor. Choose the largest of the eight clipped twin-critic scores \(\min(Q_1,Q_2)\). For comparison, branch from the same simulator position and time to evaluate a uniform direction or a privileged choice among the eight. The oracle is limited to these eight one-step options. It gives no upper bound for arbitrary continuous alternatives or multiple changes.

| Seed | Stuck starts | Uniform moves | Critic moves | Uniform reaches goal | Critic reaches goal | Oracle reaches goal |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 325 | 256 | 173 | 9.25 | 10 | 33 |
| 43 | 316 | 249 | 140 | 7.125 | 0 | 30 |

A single direction change seldom restored the rest of the trajectory. The critic chose actions that moved less often than a uniform alternative in both seeds. SAC scores are trained for a stochastic continuation with entropy, whereas this test resumes the deterministic actor. A poor ranking in this test alone cannot establish that the critic failed its training objective. The observed blocked positions identify where the deterministic policy failed. They do not identify which parameter updates caused it.

## Precedents and reproducibility

[Ferraro et al., section 2.5](https://www.mdpi.com/1424-8220/22/19/7382) used a second-ranked action on repeated manipulation attempts during evaluation. [Ameloot and Van den Bussche, Theorem 4.1](https://arxiv.org/html/1511.08724) studied cycle detection with policy updates on reducible tasks under fairness assumptions. The simple per-start observation above is a finite-horizon property of a fixed deterministic baseline. No novelty claim is made for cycle detection or trying a second action.

Use trusted local archives only. The DQN archive diagnostic reads pickled replay boundaries. From the repo root with the project environment active, use a fresh destination. The two historical matched seeds require explicit bulk-evaluation permission. Omit that flag for a new sealed stream.

~~~sh
export PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/audit_policy_loops.py runs/icml-dec13/matched --seeds 123 456 --allow-bulk-evaluation --rollouts --out runs/loop-analysis
python scripts/probe_unseen_goals.py runs/icml-dec13/old-routes/audit --loops-only --out runs/loop-analysis
python scripts/audit_sac_routes.py --reference runs/icml-dec13/sac-centres/seed_42.json runs/icml-dec13/sac-centres/seed_43.json --alternatives --out runs/loop-analysis/fixed-points
~~~

For new output from the notebook's centre audit supply the single paired-routes JSON file as the reference. The notebook can rebuild earlier audits with the historical source runs present.
