# Successor features in discrete navigation

Imagine you remember how to walk to the bakery. Your next destination is the park on the same street. You can ask where your bakery route would take you, then stop when you reach the park. Counting only steps up to the bakery would hide anything farther along the street. Counting beyond the park would also be wrong.

This motivates two **tabular, interaction-budget controls**. Both acquire tasks online, save one greedy policy per completed task and use an explicit reward feature map. The comparison asks how much it helps to re-evaluate those policies when a new destination arrives. Their growing policy bank protects past behaviour by construction. The key comparison with TBTRL is the cost of that protection and the resulting acquisition speed.

| Method | Evidence at a new task | How it acts on a past task |
|---|---|---|
| SF | Starts with zero action features and learns from current transitions | Looks up the stored policy for that task |
| SF + GPI | Also evaluates all previous policies on the observed dynamics, stopping at the new goal | Same lookup rule |

## What these controls implement

[Barreto et al. (2017)](https://proceedings.neurips.cc/paper_files/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) combine successor features (SF) with generalised policy improvement (GPI) for tasks sharing dynamics. This implementation adapts those principles to the repository's **changing goal-dependent termination**. It uses an empirical model for the old-policy evaluations, a known reward basis and a tabular online learner. It is a local control, with no claim to reproduce a paper's complete training procedure or current best performance.

The choice of reward basis here gives the learner privileged structure. [Barreto et al. (2018)](https://proceedings.mlr.press/v80/barreto18a.html) also study using rewards as features, so handcrafted features are specific to this control and cannot be assumed necessary for all SF methods. [Nemecek and Parr (2021)](https://proceedings.mlr.press/v139/nemecek21a.html) investigate selective policy caching. This experiment caches every policy. [Robust Successor Features (2026 preprint)](https://arxiv.org/abs/2609.31016) addresses changes in reward and transition kernels under linear-MDP assumptions. Testing that algorithm would require a separate protocol and implementation.

### Immediate reward and current-task updates

Number the positions in the public observation box from 0 to \(N-1\), including invalid cells. A training transition with source \(s\) and destination \(x\) activates one entry in a vector of length \(2N\),

\[
 f(s,a,x)=e_{x+N\mathbf1[x=s]} .
\]

The first half of \(w_g\) contains the step reward, the second half the wall penalty. Override both entries for \(g\) with the goal reward. Thus \(f^\top w_g\) gives the exact simple reward, including a blocked action at the goal. Every real training step checks this identity and the goal termination flag. The layout's free-cell list is used only by the independent exhaustive evaluator. The layout file hash protects provenance.

For each new task initialise \(F_g=0\). At each observed step make a full unit-step backup. Let \(a^*=\arg\max_b F_g(x,b)^\top w_g\). Then

\[
 F_g(s,a)\gets f(s,a,x)+\gamma\mathbf1[x\ne g] F_g(x,a^*).
\]

Taking the dot product with \(w_g\) produces the scalar Q-learning backup exactly. This justifies using the non-GPI variant as a tabular acquisition control. A unit step is appropriate for this deterministic target conditional on the current table. We make no finite-budget convergence claim. Time limits bootstrap. Optional terminal-source masking skips updates whose source is the current destination.

### How old policies enter

At the switch freeze the observed transition table for calculating the GPI envelope. For a saved policy \(\pi\), build the matrix \(P_g^\pi\) with a one at \((s,x)\) when the chosen transition is known and \(x\ne g\). Other entries are zero. Let \(B^\pi\) store the immediate feature rows for the chosen actions. An unknown edge has zero immediate features and zero continuation. Solve

\[
 (I-\gamma P_g^\pi)U_g^\pi=B^\pi .
\]

Since each row sum of the nonnegative matrix \(P_g^\pi\) is at most 1 and \(0<\gamma<1\), the Bellman map contracts in the maximum entry norm. This linear system has a unique solution. For any known first action followed by policy \(\pi\), its successor feature and value in this empirical model are

\[
 \Psi_g^\pi(s,a)=f(s,a,x)+\gamma\mathbf1[x\ne g] U_g^\pi(x),
 \qquad Q_g^\pi(s,a)=\Psi_g^\pi(s,a)^\top w_g.
\]

For example, with route \(0\to1\to2\), discount 0.8 and unit terminal reward, the first move scores 1 for goal 1 and 0.8 for goal 2. Reusing the vector that stops at 1 and changing its reward vector alone would give 0 for goal 2.

For known first actions, take the largest projected value over the saved policies. Unobserved first actions have no transfer vote. The exploitation action maximises the larger of this envelope and the online learner's value. The online backup itself always uses the learner's own greedy continuation. The envelope is fixed throughout that task. The transition table continues to accumulate training observations for the next switch. Incomplete transition coverage and an imperfect current value table preclude an unconditional improvement guarantee.

## Protocol, costs and verification

The implementation shares the DQN configuration's task order, training seeds, epsilon schedule, interaction limit, early-stop rule, sampled return threshold and evaluation seeds. Checks occur at multiples of the least common multiple of training and evaluation frequencies once warmup has elapsed. SF begins updating immediately. A neural minibatch and a tabular backup differ in work. The returned learning curves record sampled undiscounted episode return, while `routes` holds deterministic success over each revealed goal's non-goal starts. Repeated route measurements for a fixed policy are identical on these deterministic maps.

With \(A\) actions and \(T\) completed tasks, both variants retain an int32 successor table and int32 greedy policies, \(4N(A+T)\) bytes before serialisation. The active NumPy float64 SF array occupies \(16AN^2\) bytes. GPI solves \(T\) dense systems at a switch, with \(O(T(N^3+AN^2))\) arithmetic and \(O(N^2+AN^2)\) temporary storage beyond persistent data. Counters cover table bytes and solves, excluding Python overhead, solver workspace and audit files. Report these separately from K-bounded replay. These CPU-only tables should be run with single-thread BLAS.

[run_sf](../src/tbtrl/experiments/sf_control.py) accepts one validated seed and a discrete Maze or FourRooms DQN config, with simple rewards and no slip. Choose a separate output directory per arm. A restart validates source, runtime, layout, settings and task order. Only the revealed task prefix enters training and evaluation. Each atomic JSON boundary contains the policy bank, observed transitions and results so far. A partially trained task restarts at its last committed boundary.

[Tests](../tests/test_sf_control.py) cover the example above, a scalar Bellman cross-check over all deterministic policies of a tiny problem, unexplored edges, closure under the scalar projection, real task prefixes on both layouts, resumption and stale-data rejection.
