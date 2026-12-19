# FourRooms covariance pilot and the continuous Maze check

14 December 2026 · development data only

## Discrete FourRooms

I ran the [DQN scale comparison](../experiments/working/TBTRL_FourRooms_DQN_Ablations.ipynb) for one seed, 10 goals and 12,000 environment steps per goal in each of three arms. That is 360,000 training interactions on CPU. Models used their full widths and rank 16. The reference keeps both soft radius penalties and uses no covariance term. Both other arms add the same covariance coefficient, 0.01. The [protocol](ablation-study.md) defines all metrics.

**No arm passed the acquisition criterion on any goal.** Each task got only four evaluation opportunities. Epsilon was still about 0.81 at the end of each task under the unmodified 60,000-step decay. Greedy evaluation uses no exploration. Substantial training with lower exploration remains untested. There is no useful separation in capped acquisition steps here.

| Covariance | New success at acquisition, goals 2–10 | Old success at acquisition, goals 1–9 | Old success after task 10, goals 1–9 | Final minus acquisition |
|---|---:|---:|---:|---:|
| Off | 1.66% | 4.31% | 9.95% | +5.64 pp |
| Identity | 9.29% | 11.11% | 1.00% | −10.12 pp |
| Scaled, $I/32$ | 1.66% | 4.31% | 4.15% | −0.17 pp |

Each percentage covers nine goals and 67 non-goal starting cells per goal. For example, the reference scored 26/603 at acquisition on goals 1–9 and 60/603 after goal 10. Improved average success on old goals can coexist with very poor absolute performance. None of these findings establish which regulariser to use.

![Final greedy route outcomes for three pilot arms](fourrooms-covariance-pilot.svg)

| Arm | Reached | Wall self-loop | Two-cell loop | Additional successes after one runner-up action |
|---|---:|---:|---:|---:|
| Off | 60 | 18 | 525 | 0 |
| Identity | 6 | 293 | 304 | 3 |
| Scaled | 25 | 535 | 43 | 8 |

The first three outcome columns partition the 603 starts in each arm. No longer cycles or unresolved timeouts occurred. The intervention column is separate. A single second-choice action was allowed at the minimum-gap position of the first detected one- or two-cell loop. [Simulator checks](../scripts/audit_policy_loops.py) agreed with the graph calculation for the success flag and mean length of both policies. They do not establish that repeated deviations would work. The policy was stationary and the maze deterministic.

Each arm reported zero terminal-source rows in 86,784 historical refresh samples. The pilot used one physical replay group per task. It cannot establish a benefit of masking under archive sharing.

### Reproduce or inspect

This is the historical soft-penalty protocol. Use the FourRooms DQN notebook and source at commit `0e54999` for these overrides. The version 2 notebook now uses the projected Maze follow-up settings. Leave training off for saved analysis. Scores and checkpoints on the original machine are under `runs/tbtrl-pilot-dec14/fourrooms-dqn/full-12000/forward/`. For a fresh run elsewhere, enable training with a fresh run ID.

```python
RUN_ID = "tbtrl-pilot-dec14"
GROUPS = ("scale",)
SEEDS = (707,)
STEPS = 12_000
DEVICE = "cpu"
SMOKE = False
REVERSE = False
ZERO_WALL = False
```

Training used Python 3.12.13, PyTorch 2.12.0, NumPy 2.4.4 and Gymnasium 1.3.0. Source SHA-256 was `feb2ad040ec2920187db9ca903c6945560396fbcb727186881c65ee9a812d670`. The FourRooms JSON SHA-256 was `b4fbe9e80b73a4f8fd44c4137e1ec8f27ef81f6abac507a929aa77970fac7657`.

## Historical continuous Maze, seed 42

I also reran the [existing analysis](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb) on the saved bounded SAC pilot, with K = 2 and 128 historical samples. This is an earlier protocol with different reset and replay settings. Its numbers should not be pooled with the new studies.

| Goal | Successful centres on acquisition | Successful centres at the end | Lost routes | First sampled criterion |
|---|---:|---:|---:|---:|
| 1 | 0/51 | 0/51 | 0 | Miss |
| 2 | 51/51 | 25/51 | 26 | Miss |
| 3 | 51/51 | 12/51 | 39 | 70,000 |
| 4 | 51/51 | 51/51 | 0 | 50,000 |

Goal 1 shows acquisition failure. Goals 2 and 3 show loss of previously successful routes. Goal 2 passed all fixed-centre starts at its endpoint without enough consecutive passing sampled checks to register a criterion hit. Keep the endpoint and acquisition measures separate. A prior scalar-temperature comparison also gave 0/51 versus 51/51 successful starts in a single case. That motivated the new matched network-by-temperature experiment. It cannot establish general transfer on its own.

**Next experiment.** First run the full-budget `main` comparisons. A learner must acquire tasks consistently before a small forgetting score becomes persuasive. Then compare the discrete `scale` arms over the complete exploration schedule and the continuous `temperature` controls. Reserve separate seeds and a reversed order for confirmation. Treat the 603 starts as correlated observations from one stream.
