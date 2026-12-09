# TBTRL results consolidation — 7 December 2026

Checked commit `4855d4c` (`non smoke run`). Its notebook now records the full φ probe: 135/135 checkpoint–goal trials and 2,430 metric rows, on CPU. The preceding commit added the probe implementation; this commit updates the notebook parameters and outputs. No action-gap intervention is implemented in this commit.

**Overall assessment.** Learned φ contains useful information that fresh task vectors can extract for unseen goals. Replay helps preserve that information and improves the acquisition–retention trade-off relative to sequential fine-tuning. Reliable complete policies remain harder to recover than local action predictions. The basis selector has not demonstrated a consistent advantage over random selection.

**Provenance and scope.** This consolidation reads the committed notebook and the full saved outputs in `runs/maze-dqn-phi-probe-v1/full` and `runs/maze-dqn-fixed-budget-recovery-v1/full`. All probe source SHA-256 fingerprints match their files. Per-trial probe rows agree with the aggregate summary, with no duplicate metric keys. The earlier acquisition/recovery aggregates were independently regenerated from saved manifests and task records and match the saved outcome tables. No models were retrained and no source experiment records were modified. Raw runs are ignored by Git; the notebook embeds plots and logs, not the full underlying dataset.

**1. What φ can transfer.** The probe reads checkpoints before four subsequent goals arrive, fits independent fresh task vectors using oracle Q labels, and tests disjoint cells. Each largest-budget fit receives 24 training cells (96 action labels), plus 10 validation cells (40 labels); 10 cells are held out for testing. Three acquisition seeds are used. All actions at a cell share a split. Random φ has the same architecture and dimension. Values below are seed means; ± denotes seed SD, not confidence intervals.

| Frozen representation | Held-out optimal actions | Route success from held-out starts |
|---|---:|---:|
| Basis K4 | 85.8% ± 5.2 | 13.3% ± 10.1 |
| Random K4 | 85.0% ± 4.3 | 20.8% ± 16.6 |
| Sequential fine-tuning | 75.0% ± 6.6 | 10.0% ± 6.6 |
| Random φ | 25.0% ± 9.0 | 4.2% ± 1.4 |

Basis K4 accuracy rises from 76.7% to 80.0% to 85.8% with 8/16/24 training cells. Random K4 rises from 75.0% to 84.2% to 85.0%; fine-tuning from 65.8% to 70.8% to 75.0%. This supports useful linear accessibility and label efficiency in the offline probe. It does not establish faster online RL, task-similarity geometry, or a benefit unique to basis selection.

**2. Relearning a task vector does not generally restore the old policy.** Final-φ probes cover the eleven earlier goals, with an independent readout fit per goal. Original and refitted policies below use the same held-out starting cells, at the 24-cell budget. These are separate fitted readouts, not one simultaneously retrained shared ψ network.

| Source | Original local action accuracy | Refit local action accuracy | Original route success | Refit route success |
|---|---:|---:|---:|---:|
| basis-k4 | 84.8% | 90.9% | 57.9% | 42.7% |
| random-k4 | 89.7% | 88.2% | 67.0% | 35.8% |
| fine-tuning | 66.7% | 65.2% | 16.1% | 13.0% |

For basis K4, test Q MSE falls from 0.00524 to 0.00043 and local action accuracy improves, yet route success falls from 57.9% to 42.7%. Lower average Q error is therefore insufficient to establish policy recovery. This experiment also does not show that all useful information survives in final φ, or that ψ alone causes forgetting. Fresh vectors are unconstrained and bypass the shared goal encoder; regularised least-squares fitting is not a complete test of every policy accessible through φ.

**3. What actually happens on failed probe routes.** I reconstructed deterministic rollouts from the saved all-state predictions for frozen learned φ, using the largest label budget, four next goals and three seeds (120 starts per condition). This is additional analysis of existing predictions, not training.

| Source | Successful starts | Failed starts | Failures entering multi-state cycles | Failures stuck in self-loops |
|---|---:|---:|---:|---:|
| basis-k4 | 16/120 | 104 | 102 | 2 |
| random-k4 | 25/120 | 95 | 94 | 1 |
| fine-tuning | 12/120 | 108 | 98 | 10 |

For basis K4, 74 of 104 failed routes first take a suboptimal action outside the held-out test-cell set (39 at fitted cells, 13 at validation cells, 22 at unused cells). For random K4, this is 67 of 95. The local-accuracy metric checks ten cells, while complete routes traverse other cells too. A wrong move can feed a deterministic loop. This explains why high held-out accuracy need not imply successful navigation. It does not establish that small margins or sequential drift caused these errors: this probe does not track the same decisions before and after a new task.

**4. The earlier online acquisition–retention trade-off.** All acquisition tasks consume 100,000 interactions. Threshold cost records the first patience-qualified crossing, or the full budget on failure; it is not the actual training budget or wall-clock speed. Final retention is mean success over the eleven earlier goals. Scratch is the factorised DQN scratch control, not a conventional nonfactorised DQN.

| Method | Threshold reached / 36 | Mean threshold cost | Final old-task success |
|---|---:|---:|---:|
| scratch | 35 | 57,861 | — |
| fine-tuning | 35 | 21,111 | 15.9% |
| basis-k2 | 34 | 36,639 | 33.0% |
| random-k2 | 24 | 59,083 | 60.6% |
| basis-k4 | 35 | 27,861 | 63.3% |
| random-k4 | 35 | 30,694 | 76.1% |
| basis-k8 | 35 | 26,694 | 84.1% |
| random-k8 | 35 | 27,028 | 86.7% |

Fine-tuning acquires quickly but retains poorly. Replay improves retention while keeping acquisition threshold cost below scratch. Basis K4 acquires modestly sooner than random K4 but retains less; their frozen-φ new-goal accuracies are nearly equal. At K8, random and basis have similar acquisition costs, with random showing higher mean retention. No consistent basis-selection advantage is established. Known K1/K11 selector-control questions remain deferred; this consolidation does not resolve them.

**5. Recovery can harm other tasks unless they remain protected.** Recovery probes branch independently from each final checkpoint. Conditional costs below exclude zero-step retained goals. Cross-condition conditional costs involve different task subsets, so they are not a clean universal speed ranking. Other-task changes are percentage points, averaged over adapted trials within seed, then across seeds.

| Condition | No-replay adaptation cost | With-replay adaptation cost | Other-task change without replay | Other-task change with replay |
|---|---:|---:|---:|---:|
| basis-k4 | 14,523 | 16,417 | -54.0 pp | -2.3 pp |
| random-k4 | 14,411 | 21,036 | -62.8 pp | -1.6 pp |
| basis-k8 | 12,917 | 12,958 | -69.8 pp | -3.5 pp |
| random-k8 | 13,886 | 11,286 | -68.2 pp | -1.3 pp |

All 36 targets per listed condition reach the recovery criterion under both procedures. This does not mean one resulting model retains every recovered task: each probe is an independent branch. Removing replay also changes the sampled goal-regularisation scope, so this is a protocol comparison rather than a pure single-loss ablation.

**6. The joint-fit control needs calibration before a mechanistic claim.** At 24 cells, next-goal learned-joint action accuracy is 37.5% (basis K4), 35.8% (random K4) and 36.7% (fine-tuning), versus 42.5% for random-joint. Fresh-vector joint Adam fits have 500 updates; the best validation iterate is the last one in 8/12, 9/12 and 10/12 trials respectively. Frozen readouts use a ridge solve, so frozen-versus-joint differences combine model flexibility with optimisation differences. These results do not demonstrate an adaptation advantage or prove that updating φ destroys knowledge.

**What can currently be claimed.** On this fixed Maze task sequence, replay-trained state–action features support substantially better held-out optimal-action prediction for new goals than matched random features; bounded replay improves the online acquisition–retention trade-off relative to fine-tuning. However, better local value prediction does not guarantee route success, and fresh readouts do not generally recover old policies.

**What remains unproved.** Reliable zero-shot retention, causal online speedup specifically due to φ, meaningful task-similarity geometry, superiority of basis over random selection, benefit from SIGReg, and neural continual-retention benefit from gap enlargement. Three seeds and one environment/task order limit generality.

**Next experiment.** First separate readout optimisation from representation capacity: compare an all-state frozen-readout capacity check with the held-out probe, and compare head-only versus joint gradient fitting under matched initialisation/solver budgets. The all-state check must be labelled in-sample, not generalisation. For the proposed gap-enlarging target, use a separate controlled ablation with fixed K, replay samples, architecture and regularisers; measure harmful flips on previously correct states, original-task route success, acquisition cost, output scale/sensitivity and update time. Exact tabular gap expansion discussed previously is not a neural retention result.

**Artifacts.** [Committed full probe notebook](../experiments/working/TBTRL_GridworldMaze_DQN_PhiProbe.ipynb); [full probe metrics](../runs/maze-dqn-phi-probe-v1/full/summary.json); [consolidated numeric summary](../runs/tbtrl-consolidation-4855d4c/summary.json); [consolidated figure](../runs/tbtrl-consolidation-4855d4c/consolidated-results.png). The generated summary also retains per-seed probe values and the rollout counts.
