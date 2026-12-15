# Do diverse action preferences help when replay opportunities are equal?

TBTRL learns a joint critic \(Q_g(s,a)=\phi(s,a)^\top\psi(g)\) while interacting with one goal at a time. Both factors can move. The experiment assumes a known goal descriptor when a task arrives, shared dynamics, and a way to recompute rewards and terminations on transitions for revealed goals. It uses no future goals in training. The standard runner also evaluates the configured goals offline, including future goals. Never tune on those scores. For a sealed stream, append only one newly revealed goal to the run at each task boundary.

## What the saved Maze policies show

These are descriptive results from the earlier fixed-budget study. All 12 tasks received 100,000 interactions each. Every method met its acquisition criterion on all 33 post-first tasks across seeds 42, 123 and 456. Times below are first recorded thresholds, with the existing evaluation cadence and patience. They measure interactions. The final agent is evaluated on each of the preceding 11 goals from all 51 nonterminal starts, excluding the last trained goal.

| Method | Interactions to threshold, mean by seed | Final old routes, by seed | Mean old routes | Added by one oracle edit per goal |
|---|---|---|---:|---:|
| Sequential fine-tuning | 16,909 / 16,364 / 17,182 | 16.8% / 17.5% / 17.1% | 17.1% | 8.0 pp |
| Basis K=4 | 22,091 / 25,364 / 25,091 | 60.1% / 61.7% / 50.6% | 57.5% | 12.5 pp |
| Random K=4 | 27,818 / 22,909 / 31,091 | 72.7% / 74.2% / 67.2% | 71.4% | 13.7 pp |

Random replay retained more than basis in each seed. Fine-tuning crossed the learning threshold sooner in all three. No tested method dominated both objectives. Seeds are the replicate unit. Treating starts or goals from one network as independent runs would understate uncertainty. The original selector used the same selection seed across runs. The three training seeds do not sample three independent random assignment schedules.

During the last task the basis selector used some goals just 2–4 times and others 303–327 times out of 330 refreshes. The random selector used each 112–133 times. This motivates a coverage control. Correlation with replay frequency alone cannot establish the mechanism.

### One wrong turn can block a corridor

For each goal, compare its acquisition and final greedy decisions. Among states where the acquired choice was optimal in the known deterministic maze and the final choice was suboptimal, try putting back one acquired action at a time. Evaluate from every start with the original horizon, an absorbing goal and the actual transition table. Report the single largest net gain, including the option to change nothing. Every unedited route count is checked against the checkpoint audit. A different state can be chosen per goal. This deliberately uses the answer key and the evaluation starts to isolate failures. The outcome cannot be credited to a learned method.

The largest case was seed 456, basis K=4, goal 11. A left turn at (4, 3) cycles back from its neighbour. Restoring the down action changes success from 1/51 to 34/51. Many starts share that cell.

## Mathematical scope

For the unique original greedy action \(a^*\), define its gap over a competitor as \(d_b=Q(a^*)-Q(b)>0\). Write the later critic as \(Q'=Q+\delta\) at this state. The later policy strictly prefers the same action exactly when
\[
\delta(b)-\delta(a^*)<d_b \quad\text{for every } b\ne a^*.
\]
This follows by subtraction. A sufficient condition is \(\min_b d_b>2\|\delta\|_\infty\) with the minimum over competitors. Any common offset cancels in the exact test. Ties require the implementation's actual argmax rule. In the maze, changing between equally optimal actions can preserve success.

### Two controls and a candidate

All use the existing global archive. The old-task objective count is \(k=\min(K,R,n)\) for \(n\) eligible candidates. Each update samples exactly \(R\) historical transitions when \(k>0\), otherwise zero. Each old loss is a sample mean. Uniform weighting averages these means across selected objectives. SAC reuses those transitions for its configured actor replay term and both critics. The actor must have its replay term enabled to receive that loss. The experimental selectors do not require a behaviour teacher or an extra copy of historical parameters.

1. Random chooses a uniform subset without replacement at each refresh.
2. Balanced selects the least often chosen remaining goals first and breaks ties randomly.
3. Contrast uses the same exposure rule. Within a tie it prefers the largest norm left after removing the span of contrasts already selected. It uses unit length only for this detached selection calculation. It does not constrain training embeddings.

For a fixed candidate set, initialise counts at zero. Suppose the counts are all \(m\) or \(m+1\). If at least \(k\) counts equal \(m\), incrementing \(k\) of those gives only \(m\) and \(m+1\). Otherwise increment all of them and the remaining picks among \(m+1\), giving only \(m+1\) and \(m+2\). Induction and total count \(tk\) imply each count after \(t\) refreshes is either \(\lfloor tk/n\rfloor\) or \(\lceil tk/n\rceil\) for \(n>0\). Membership changes reset the counts. This guarantees exposure in refreshes only. Partial windows, spare samples, eviction and changes in the gradients all limit what follows from it.

For DQN the contrast profile uses up to 32 states from the current minibatch. For each state it concatenates all \(Q_g(s,a)-\mathrm{mean}_{a'}Q_g(s,a')\). For SAC use the clipped twin critic \(q_g=\min(Q_{1,g},Q_{2,g})\) and compare \(q_g(s,a)-q_g(s,-a)\) at the recorded normalised action. Both calculations are invariant to adding any state and task dependent constant to action scores. Any simultaneous change of the effective factors \(\phi\mapsto A\phi,\ \psi\mapsto A^{-T}\psi\) with invertible \(A\) preserves the scores by multiplication. These statements concern the scores and selector, not invariance of the regularised training dynamics.

A direction and its negative span the same line even when the preferred actions are opposite. Reflection misses even functions of continuous actions, including a symmetric quadratic. Current-state probes can miss precisely the historical bottleneck we care about. Neither the rank nor the count proof certifies retention. The candidate can be rejected if it fails to improve on balanced or random replay.

### How long can one goal be left out?

Assume the same \(n\) candidates from zero counts, and \(1\le k\le n\) distinct selections per refresh. Let \(g=\gcd(n,k)\). During any consecutive \(r\) misses after refresh \(t\), the count for this goal is unchanged. The count guarantee implies

\[
\left\lfloor (t+r)k/n\right\rfloor\le \left\lceil tk/n\right\rceil
\quad\Longrightarrow\quad
r\le \left\lfloor(2n-g-1)/k\right\rfloor.
\]

Indeed, if \(tk\bmod n=0\) then \(rk<n\). Otherwise the remainder \(s\) is at least \(g\), so \(rk<2n-s\le 2n-g\). The last strict inequality on the integer \(rk\) accounts for the subtraction of one. The bound is tight for random tie breaking. For \(k<n\), take a refresh with \(tk\bmod n=g\), consider a high-count goal, and defer it in every tie until it must be selected. While it is above the minimum it is avoidable. Once at the minimum, it is avoidable exactly while at least \(k\) other minimum-count goals remain, which is precisely until the lower bound on the count next increases beyond its current count. For \(k=n\) there are no omissions.

Example with 11 candidates and four selections. At refresh 3 a goal can have two selections when the other ten have one. At refresh 8 it can still have two when the others have three. In this stage, each refresh lasts 100 joint updates and each selected goal receives 64 historical draws per update. The longest possible absence is 500 updates. The 330 refreshes give exactly 120 selections per goal, or 768,000 draws with replacement. This guarantee ends when candidate membership changes. Repeated resets can starve a goal even if it remains eligible.

## Cost and comparison

Candidate capacity \(M\), refresh interval \(H\), and per-task replay sample counts are logged. DQN evaluates at most \(32|\mathcal A|\) extra state-action encodings per contrast refresh. SAC evaluates up to 64 per critic. The detached matrix sent to the host has at most \(M\) rows. Selection and rank diagnostics run on CPU. Global transition slots and per-update historical training are bounded. The goal catalogue, task-to-buffer mapping, checkpoints, logs and exhaustive evaluation can grow.

For paired CPU selector tests enable canonical order, keep covariance regularisation on, set advantage alpha to zero, keep the previous model constraints fixed, and compare random, balanced, contrast and basis. Use the same seed and goal order across arms. With identical subsets the sorted sampling order assigns identical random draws and rotates any remainder across IDs. Verify the common prefix through task index 4. Keep legacy-order action-gap replications separate. Count failures at the full interaction cap and report them explicitly. Report old-goal success alongside acquisition cost and recovery.

## Can preserving the biggest directions preserve every decision?

Imagine the goal is just below a junction. If down scores 0.501 and left scores 0.500, a tiny change can make the agent turn left. Getting the scores for distant walls almost exactly right won't prevent that mistake. This is testable on the earlier checkpoints.

Take the 11 old goals immediately before and after learning goal 12. Use the 41 cells that are nonterminal for **all** 11 goals. Subtract the mean over actions at each cell for each goal, then stack the scores into two matrices \(D_0,D_1\in\mathbb{R}^{11\times164}\). Let \(P_k\) project onto the first \(k\) left singular directions of \(D_0\), capped at its numerical rank. Only the earlier scores determine the directions. The following two offline edits isolate changes in each part of the space.

\[
D_{\text{restore top}}=D_0+(I-P_k)(D_1-D_0),\qquad
D_{\text{restore tail}}=D_0+P_k(D_1-D_0).
\]

Score only decisions that were optimal before the switch and have at least one inferior alternative. A loss means the edited greedy action is strictly suboptimal under the maze oracle. Switching to another optimal action is fine. Entries below are the mean of three within-seed rates for the last switch.

| K=4 replay | Initial squared contrast captured at rank 4 | Observed losses | Losses after restoring top four | Losses after restoring tail |
|---|---:|---:|---:|---:|
| Basis | 97.10% | 8.52% | 4.62% | 7.27% |
| Random | 94.83% | 5.68% | 4.26% | 4.59% |

Even granting exact restoration of the leading directions leaves decision errors. The edits can induce different errors, so the last two columns need not sum to the observed count. These directions mix all old goals. They give a diagnostic for the research intuition, without identifying the actions a feasible four-task learner could restore. All percentages here refer to individual choices. The earlier route results measure entire paths.

There is a simple check on this calculation. Let \(m\) be the original gap between the chosen optimal action and the best inferior one. If the change in that cell's centred score vector is \(e\), then the gain of any inferior action over the original choice is bounded by \(\sqrt{2}\lVert e\rVert_2\). This follows from Cauchy–Schwarz because the difference of two action indicator vectors has norm \(\sqrt{2}\). Therefore \(m>\sqrt{2}\lVert e\rVert_2\) certifies a correct action. The audit checks the certificate against every edit. Small gaps can violate the sufficient condition even when the change has very low energy.

### A separate failure in the fine-tuning baseline

At the end, the unmodified ReLU goal encoder produced only **1, 3 and 4 distinct embeddings** for 12 descriptors across the three seeds. Respectively 12, 10 and 9 descriptors had an all-zero hidden layer. Those goals all map to the same output bias within a network, and therefore the same action scores at any common state. Both replay methods kept all 12 embeddings distinct in each seed. Distinctness alone is insufficient for retention. For the continuous Maze checkpoints both final SAC actors still distinguished all ten descriptors. We cannot explain their forgetting by this exact collision mechanism.

The DQN model now supports an optional negative slope in the goal encoder. When all first-layer preactivations are negative, the Jacobian of its raw output is zero with ReLU and \(\alpha W_2 W_1\) with slope \(\alpha>0\). Nonzero input gradients are possible in that region. Rank loss and identical policies remain possible. The default slope is zero. Compare matched fine-tuning at slopes 0 and 0.01 before attributing a performance gain to this change.

### Does task similarity reflect useful behaviour?

For each of the 55 pairs of earlier goals, compare their sets of optimal actions \(A_i(s)\) at each of the 41 shared nonterminal cells. Define disagreement as the mean of \(1-|A_i(s)\cap A_j(s)|/|A_i(s)\cup A_j(s)|\). This gives partial credit if the goals share some optimal moves. At the final checkpoint, compute Spearman correlation between this disagreement and distances in the corresponding task representations. Ties receive midranks. These exploratory results average the within-seed correlations over three training seeds.

| Distance | Basis K=4 | Random K=4 |
|---|---:|---:|
| Raw goal coordinates, Euclidean | 0.876 | 0.876 |
| Untrained goal encoder, Euclidean | 0.437 | 0.437 |
| Trained goal encoder, Euclidean | 0.672 | 0.769 |
| Trained goal encoder, unit-normalised for distance only | 0.677 | 0.769 |
| Normalised action contrasts | 0.595 | 0.706 |

Both learned goal encoders improved on the same architecture with random weights. Raw coordinates were more informative on this layout. A claim that the latent space discovers structure beyond the goal descriptor needs a stronger test. For example, compare equal-distance goal pairs with and without a wall separating them. The 55 pairs share goals, so they cannot be counted as 55 independent replicates. The fine-tuning result on seed 42 is undefined because the embedding distances are constant.

Only eight comparisons here involve a goal and two alternatives at identical coordinate distance but with different policy disagreement. Using Euclidean embedding distance to break those ties, basis chose the behaviourally closer alternative 6, 5 and 3 times out of eight. Random replay scored 5, 5 and 4. The untrained encoders scored 5 each. This small exploratory check gives no consistent advantage for learning the tie-break.

## Do the selected goals predict the others?

The [archive transfer experiments](archive-transfer.md) test this on actual subsets. They also separate the value of the learned critic from the value of saved transitions, including on 40 previously untrained destinations. The [Maze decision replay notebook](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb) reproduces the figures and contains the matched training runs. Its training switches default to off. Fresh experiments call run_goal_stream, which appends one descriptor at a time and restricts both the evaluation and the saved checkpoint to the revealed prefix. The DQN CLI defaults to this protocol. To reproduce the older bulk evaluations, use `--legacy-bulk-evaluation` on the training command and `--allow-bulk-evaluation` on verification and analysis.

## Matched CPU replications

The first five checkpoints, including online and target parameters, matched exactly across all four selectors within each seed. All 88 post-first acquisitions crossed the threshold. Every full run still consumed 100,000 steps per goal. These experiments used canonical replay draw order and the older bulk evaluation protocol. Only revealed goals entered training. Treat this as a development comparison on one sequence. Both seeds used the same random selection seed.

| K=4 method | Final old-route success, seed 123 / 456 | Mean final | Mean threshold steps after task 1 | Mean prior success when K binds | Mean threshold steps when K binds |
|---|---:|---:|---:|---:|---:|
| Random | 68.09% / 73.44% | 70.77% | 23,864 | 73.01% | 21,643 |
| Balanced | 76.83% / 73.98% | 75.40% | 28,909 | 80.18% | 29,571 |
| Contrast | 75.76% / 64.88% | 70.32% | 25,091 | 76.43% | 23,571 |
| Basis | 54.55% / 66.67% | 60.61% | 25,773 | 66.64% | 24,643 |

The last two columns average over the seven switches with more than four earlier goals, counting each switch equally. Balanced exposure bought 4.63 percentage points of mean final success over random at the cost of 5,045 extra interactions to threshold. Contrast beat random on both primary measures in seed 123 and trailed on both in seed 456. Neither result establishes a reliable joint improvement. The [trajectory audit](policy-loops.md) distinguishes uninterrupted retention from regained routes and checks how often a single changed action can help.

One separate legacy-order basis pair kept covariance regularisation on. With advantage coefficient 0 and 0.5 respectively, final old-route success was 62.39% and 46.70%, while mean capped threshold cost was 20,727 and 34,455. The latter missed the threshold on the sixth task. Do not pool this pair with canonical-order comparisons or extrapolate a one-seed result to all choices of coefficient.

## Relation to prior work

[Universal value function approximators](https://proceedings.mlr.press/v37/schaul15.html) already model goal-conditioned value and use factorisation. [Gradient-based sample selection](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e562cd9c0768d5464b64cf61da7fc6bb-Abstract.html) studies diversity in continual memory selection. [CLEAR](https://arxiv.org/abs/1811.11682) combines replay with behavioural cloning. [Disentangling Transfer in Continual Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/2938ad0434a6506b125d8adaff084a4a-Abstract-Conference.html) motivates separating actor, critic, exploration and data effects. The research question here concerns which historical task losses to update under a fixed budget. Novelty is open.

A credible paper still needs matched baselines, additional task orders and domains, uncertainty across independent runs, direct evidence of representation reuse, recovery costs, and long-horizon continuous tests. Follow the [ICML author guidance](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) for the actual submission year. Record AI assistance with experimental design, mathematical analysis, implementation, testing and drafting.

## Continuous Maze switch experiment

The temperature-carry archive contains two complete ten-goal sequences. Re-evaluating every earlier goal from all 51 non-goal cell centres confirmed substantial forgetting even with deterministic starts. The new evaluation used CPU inference from the saved MPS models. The sampled training thresholds are separate observations from the original runs.

| Seed | Earlier goals immediately after acquisition | Same goals at the end | Final goal at the end | Mean post-first interactions, sequential | Mean post-first interactions, scratch |
|---|---:|---:|---:|---:|---:|
| 42 | 456/459 | 134/459 | 51/51 | 75,556 | 256,667 |
| 43 | 458/459 | 127/459 | 51/51 | 68,889 | 235,556 |

All nine post-first goals reached threshold in every row and arm. The sequential runs also carried the SAC entropy temperature, typically starting around 0.001 after the first task. Scratch reset it to 0.1. A fresh network with the same incoming temperature is needed to separate this effect from representation reuse. Each simulation tested a finite grid of starts. Actions, motion and subsequent states stayed continuous.

These interventions diagnose the older **per-task** SAC runs. They do not test the global K selector. Each CPU restart loads the incoming actor, twin critics, target and entropy coefficient from the previous task's saved checkpoint. The original trainer's target initialisation and optimiser reset still apply. Only independent earlier replay buffers are passed into training. They were retained once at each task end and sampled without mutation. The archived final networks, future buffers and final RNG are excluded. Only use trusted local archives because the boundary includes Python objects.

Across two seeds (42 and 43), the first three switches per seed and four interventions, the 24 short runs used 10,000 random warmup interactions and 101 updates by step 10,100. Eight evaluation episodes per task were matched within each switch. All arms agreed before training. Warmup alone did not change evaluation. Results below weight switches equally, averaging within each switch first.

| Intervention | Previous goal | All old goals | Incoming goal |
|---|---:|---:|---:|
| Start | 100.0% | 89.9% | 20.8% |
| Original | 70.8% | 70.5% | 20.8% |
| Critic replay coefficient 0.05 → 1 | 87.5% | 83.3% | 20.8% |
| Actor learning rate 0.0005 → 0.0001 | 97.9% | 86.8% | 20.8% |
| Both changes | 97.9% | 87.5% | 20.8% |

All original previous-goal failures came from two switches. Seed 42 fell to 25% on the first switch, and seed 43 to 0% on the third. Lowering the actor rate left 87.5% and 100% respectively. The effect may simply delay forgetting. CPU outcomes after optimisation also differ from some historical MPS outcomes. Compare only matched CPU interventions. A useful test now is whether a temporary reduction at a switch preserves old routes without increasing time to criterion on the incoming task.

Evaluation sampled starts with replacement. At each switch, the two training seeds shared seven of the eight reset seeds. On seed 43's third switch the previous goal had only six distinct starts. The only incoming success there started inside the goal. Treat the pilot as a sensitivity test. New runs can also report every non-goal cell centre at entry and exit. This covers 51 deterministic starts for this Maze, not the continuum of possible positions. After the first update the actors can collect different transitions, so the test measures the total intervention effect.

### Temporary actor step reduction

In the longer switch test, the ramp uses the slower rate for the first 101 actor updates and returns to the original rate over 900 more. For update \(u=1,2,\ldots\),

\[
\eta_u=\eta\left[0.2+0.8\,\operatorname{clip}\left((u-101)/900,0,1\right)\right].
\]

The optimiser applies this multiplier to the step size after gradient clipping. This leaves the actor trainable throughout. Scaling gradients before Adam's moment normalisation could largely cancel the intended effect. The schedule restarts on each new sequential task, including after task-boundary restoration. Scratch, first-task and recovery configurations keep their original rate unless explicitly overridden in the phase. The feature is opt-in. Its purpose is to test whether the early advantage lasts after restoring the original rate.

### Full-centre results at 5,001 updates

We started from the same saved boundary within each seed and switch. Each arm used 15,000 interactions including random warmup. We evaluated every non-goal cell centre at both endpoints. The table averages four paired switches, entering tasks 5 and 8 in seeds 42 and 43. All three arms matched at entry. The slower and ramped arms also matched on the early sampled probes through the initial hold.

| Actor rate | Immediately previous goal | All previous goals | Incoming goal |
|---|---:|---:|---:|
| Entry, all arms | 99.02% | 32.84% | 12.25% |
| Original | 19.61% | 12.48% | 5.88% |
| One fifth throughout | 35.29% | 17.86% | 2.94% |
| Ramped | 24.51% | 11.89% | 5.88% |

The smaller fixed rate preserved more of the previous goal in three switches and tied in one, while incoming success fell on one switch and tied in three. The ramp recovered little of the previous-goal advantage and had lower average all-prior success than the original. Both conclusions concern the first 5,001 updates. No arm showed convincing acquisition by this point. These are retrospective interventions on the historical per-task replay run. They cannot establish performance of the fresh bounded SAC pilot or a general learning-rate recommendation.

### Does the entropy coefficient explain a head start?

Imagine a new agent that has learned nothing about the maze. We give it only a number that sets how much it favours exploration. Could this alone change how quickly it succeeds?

For the historical second destination and seed 42, two fresh CPU agents started with identical policy behaviour, no replay of prior tasks and the same scratch training seed of 43. Only their initial learned entropy coefficient differed. Both continued adapting it. With a larger coefficient, the SAC actor objective puts more weight on action entropy relative to expected return. A lower value can help the actor exploit a useful direction sooner. Whether that helps depends on the task.

| Initial coefficient | First three consecutive perfect checks | Sample at 100k | All non-goal centres at 100k |
|---|---:|---:|---:|
| Reset to 0.1 | Missed by 100k | 1/8 | 0/51 |
| Copied scalar 0.00154481 | 60k | 8/8 | 51/51 |

The carried arm reached all eight starts at 40k, 50k and 60k. The [endpoint audit](../scripts/audit_temperature_centres.py) restored both actors and reproduced the last sampled returns and success rates, starting at seed 200043. Both had one sampled start inside the goal. This was the reset arm's only success. The 51-centre evaluation excludes that cell.

Here one scalar from an earlier run sufficed to produce a large difference without transferring the encoders. This exposes a confound in the earlier scratch comparison. It does not explain all ten goals, measure the independent value of the representation, or establish an optimal temperature. A useful next comparison crosses fresh versus transferred networks with reset versus carried temperature, matching exploration, replay and task seeds. Keep the separate bounded pilot distinct because its first-task cap and resulting coefficient differ.

## Reproduction

From the repo root with the project environment active and the original local runs available, use a new output path for each experiment. Limit the BLAS thread pools on a laptop. The training scripts already set PyTorch to one CPU thread. Run the commands sequentially. The route and switch diagnostics read archived data. The full DQN run takes 1.2 million environment steps per seed and selector.

```sh
export PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/audit_tbtrl_retention.py --out runs/route-diagnosis --plot
python scripts/audit_decision_subspace.py runs/route-diagnosis/audit --out runs/subspace
python scripts/probe_sac_switch.py --out runs/switch-diagnosis
python scripts/summarise_sac_switch.py runs/switch-diagnosis
for selector in random balanced contrast basis
do
    nice -n 15 python scripts/run_tbtrl_replication.py 123 sigreg-on_gap-off --selector "$selector" --canonical-order --out runs/selector-study
done
python scripts/verify_matched_dqn.py runs/selector-study --seeds 123 --csv runs/selector-study/outcomes.csv
```

The original SAC archives support a separate check with fresh parameters in both arms. Run this in a separate output directory after other training has finished. This pilot fixes the interaction cap, and reaching it without meeting the threshold is a censored failure. Reindexing the task changes the post-training sampling seeds. The training seed for the learning curve and threshold is preserved.

```python
from pathlib import Path
import torch
from tbtrl.experiments.runner import run_experiment
from tbtrl.experiments.sac_switch import temperature_controls

torch.set_num_threads(1)
source = Path("runs/maze-transfer-10goals-3seeds-temperature-carry-v1/full")
for name, cfg in temperature_controls(source, seed=42, task=1, steps=100_000).items():
    [row] = run_experiment(cfg, Path("runs/temperature-control") / name,
                           device="cpu", modes=("scratch",), verbose=False)
    print(name, row["initial_alpha"], row["solved"], row["steps_to_threshold"])
```
