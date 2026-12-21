# Maze DQN comparisons

Development data for the [Maze notebook](../experiments/working/TBTRL_GridworldMaze_DQN_Ablations.ipynb). See the [study design and equations](ablation-study.md) for the replay budgets and the departures from the published algorithms.

## Historical comparison

The original MPS runs used 100,000 steps per goal on 12 consecutive goals, in the same order for seeds 42, 123 and 456. At every boundary the original evaluator saw the complete list. The current CPU scorer used only the destinations already learned at each of the 144 checkpoints. No training was repeated.

The tables give the mean and sample standard deviation across seeds. Steps count the third consecutive passing check, charging 100,000 for misses. Steps and new-goal success cover goals 2–12. Old-goal success tests goals 1–11 at the final boundary. Each goal has 51 non-goal starts. Scratch learns each goal independently and has no shared final policy.

| Method | Steps to criterion ↓ | New goals ↑ | Old goals at end ↑ |
|---|---:|---:|---:|
| tbtrl | 27,273 ± 4,118 | 96.4% ± 1.6% | 71.4% ± 3.7% |
| fine-tune | 16,818 ± 417 | 97.2% ± 2.5% | 17.1% ± 0.4% |
| scratch | 56,909 ± 2,799 | 98.7% ± 0.4% | — |
| basis | 24,182 ± 1,816 | 99.1% ± 1.2% | 57.5% ± 6.0% |

Each method reached the acquisition criterion for every post-first goal. Random-K4 used about 52% fewer steps to criterion than scratch. Fine-tuning was about 10,455 steps faster than Random-K4 but gave up 54.2 percentage points of final retention. Basis-K4 learned faster on average than Random-K4 and retained fewer routes. These are differences in time to criterion. Training continued to the fixed horizon in every case.

## Tabular comparisons

The three CPU methods used the same seeds, interactions, task order and evaluation grid as above. Evaluation saw only the current prefix. Comparisons across protocols are exploratory.

| Method | Steps to criterion ↓ | New goals ↑ | Old goals at end ↑ |
|---|---:|---:|---:|
| sf | 10,727 ± 417 | 100.0% ± 0.0% | 100.0% ± 0.0% |
| sf-gpi | 10,364 ± 273 | 100.0% ± 0.0% | 100.0% ± 0.0% |
| spectral-sf | 95,515 ± 4,034 | 66.0% ± 2.3% | 59.5% ± 1.5% |

[Tabular SF and SF+GPI](sf-control.md) have a known reward basis and keep a policy per goal. They acquired every goal perfectly by its final checkpoint and could retrieve those policies unchanged. SF+GPI used about 364 fewer steps on average than plain SF. The small difference makes the tabular control important for separating a benefit of policy reuse from easy tabular learning. [Online Spectral-SF](comparator-evidence.md) has a different graph and readout budget.

## Neural pilot

All six methods used the sequential evaluator on CPU, seed 42, three goals and 30,000 steps per goal. K4 has room for every previous objective at this length. The exploration schedule takes 60,000 steps to decay. The pilot ends each goal halfway through that schedule. Compare these rows only with one another. The first column tests the first goal at acquisition, before replay can help. The last column is the peak absolute value across saved checkpoints, tested goals and live starts.

| Method | First goal | Later criterion hits | New goals 2–3 | Final goals 1–2 | Peak absolute Q |
|---|---:|---:|---:|---:|---:|
| tbtrl | 74.5% | 0/2 | 70.6% | 61.8% | 0.979 |
| per-goal | 74.5% | 0/2 | 70.6% | 61.8% | 0.979 |
| uvfa | 60.8% | 0/2 | 96.1% | 58.8% | 1.008 |
| usf | 0.0% | 0/2 | 0.0% | 0.0% | 11.694 |
| simple-sf | 0.0% | 0/2 | 33.3% | 29.4% | 1.633 |
| slow-sf | 0.0% | 0/2 | 25.5% | 20.6% | 1.075 |

The local USF adaptation failed to acquire the first goal. All 51 greedy first-goal estimates exceeded 1, with a maximum of 3.77. An episode can receive at most one positive reward of 1. Since all other rewards are nonpositive, the discounted return is at most 1. A high positive estimate shows overestimation here. A large negative value alone would be inconclusive because wall penalties can accumulate.

### First-goal follow-up

Section 7 repeats just the first goal at 100,000 steps for the three neural SF models. On CPU with seed 42, each model reproduced its own ten recorded evaluation scores through step 30,000. The longer budget alone did not produce reliable acquisition. None met the three-check criterion.

| Method | Starts solved at 30,000 | Starts solved at 100,000 | Final peak absolute Q |
|---|---:|---:|---:|
| USF | 0/51 | 0/51 | 1.959 |
| Simple SF | 0/51 | 11/51 | 0.977 |
| Fast and Slow SF | 0/51 | 2/51 | 0.250 |

These are [local adaptations](ablation-study.md#neural-successor-controls). The failures precede any replay or task switch. They cannot establish a TBTRL transfer advantage. Check learning rates, reward and successor loss weights and the quality of reward predictions under comparable tuning budgets. Fix the design before collecting new seeds and orders. A full K4 comparison requires at least six goals, with the same sequential evaluator for every method.

## Local outputs

The three first-goal checks use `runs/tbtrl-dqn-sf-first-goal-v1/maze-dqn/full-100000/forward/seed_42/`. Each method has its own checkpoint, manifest and evaluation history.

The notebook defaults load the original four methods and display completed comparison reports in Section 6. Results stay under `runs/` on the experiment machine. The main and tabular reports use `tbtrl-dqn-ablation-v2/maze-dqn/full-100000/forward/reports/` with groups `main` and `tabular`, each followed by `42-123-456/with-followup/`. The neural pilot uses `tbtrl-dqn-neural-cpu-pilot-v1/maze-dqn/full-30000/forward/reports/neural/42/first-3/`. See `summary.csv`, `tasks.csv`, `first-goal.csv` and `report.json` for measurements and provenance.
