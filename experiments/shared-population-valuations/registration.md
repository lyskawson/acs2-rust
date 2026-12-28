## Goal

`goal-value-baselines` compared whole agents, which differ in rules, moves and values at once. ACS2 with one value per goal, r(g), ends far above ACS2
but loses to a table without rules on most mazes and stays at 0.67 on MazeMA. The working explanation: a rule that predicts correctly still averages
its value over goals and over cells; r(g) removes the first average and keeps the second. This study tests that with one population and one stream of
moves per run, valued in five ways that differ only in what shares a number.

## Definitions (binding)

**Notation.** p is the whole perception: observation o (eight cells) and goal g. A training step is (p, a, ρ, p′). [A] is the action set after ALP has
learned from the step, M(p′) the match set of p′ after ALP. β = α = 0.05, γ = 0.95. A step that reaches g has no γ term; a truncated end bootstraps.

**Five valuations,** all updated once per training step, after ALP, from the same step:
1. `shared`: one r per rule. For every rule in [A]: r ← r + β·[ρ + γ·max q·r − r], the maximum over rules of M(p′) that anticipate a change. ACS2's own.
2. `goal`: one r per rule and goal. The same with the entries of g. This is ACS2 r(g).
3. `observation_goal`: one r per rule and whole perception. The update writes entry p of every rule in [A]; the bootstrap reads entries p′ of the
   rules in M(p′). Only cells with equal observations still share a value.
4. `state_list`: V(p) with the update, prediction and choice of `acs_svl`, using this run's population as the model.
5. `action_table`: Q(p, a) with the update and choice of `q_learning` at α = 0.05.

**Rule changes** for valuations 1–3, as the archived agents treat r and r(g): a covering rule starts at 0 everywhere; an ALP child copies all entries of its
parent; a child absorbed by an existing rule leaves that rule's entries alone; a removed rule takes its entries along. An entry never written or
copied reads 0.

**Choice.** Valuations 1–3 choose as `acs2_per_goal_reward` does, with their own entry in place of r(g): highest q·r·numerosity among matching rules that
anticipate a change, ties by its shuffle, a uniformly random action when there is no such rule.

**Arms.** They differ in the valuation that makes the greedy training moves; the other four are passive and never touch a rule, a move or a random stream.
- `moves_by_shared`, the archived `acs2`;
- `moves_by_goal`, the archived `acs2_per_goal_reward`.

2 arms × 28 mazes × seeds 42–61 = 1,120 runs. Mazes, groups, pair protocols, caps L, budgets, checkpoints and thesis names as in
`per-goal-reward-ablation`. This stage runs seed 42.

**Evaluation** at every checkpoint: the test block at L and at 100 steps for all five valuations, each valuation and cap with its own evaluation stream. The
arm's own valuation at L also produces everything its archive has, with the archive's stream.

**Single-goal control.** `moves_by_shared` with one fixed goal per run: 300k steps, checkpoints up to 300k, seeds 42–61, starts drawn from that goal's training
starts. Goals: order a maze's k goals by row and column and take the zero-based positions ⌊k/4⌋, ⌊k/2⌋ and ⌊3k/4⌋; on MazeMA all 15. That is 27 × 3 × 20 + 15 × 20 =
1,920 runs. The test covers every free cell except the goal as a start, at L and at 100, with the goal's test-block starts as a second view. Starts that
training can never visit, and in the test at L starts whose shortest path is longer than L, are left out of the means and listed. All in this stage.

**Decision table.** Seeds 42–46, both arms, at 30k, 100k and the final checkpoint: for every free cell, every other cell as goal and each of the eight moves,
- the score each valuation gives the move in its choice;
- for `state_list`: the best rule's q, the predicted observation, the true next observation from this cell, and V of both perceptions;
- the shortest distance to the goal after the move.

About 187,000 rows per checkpoint over the 28 mazes.

**Trainable pairs.** A test pair is trainable if its start perception can occur in training as the state in which a move is made: a training start of that goal, or
a cell entered from one without passing the goal; any cell with the same observation counts.

**References,** never re-run: `acs2` and `acs2_per_goal_reward` from their archives; `q_learning` at 0.05 and `acs_svl` from `goal-value-baselines`.

## Registration

Commit one registration with this whole section before the first run on a study maze; unit tests are exempt. Statistics, ceiling, group verdicts, the
inclusive thresholds with absolute tolerance 1e-12 and the treatment of zero variance are those of `goal-value-baselines`.

- **Comparisons at L,** per arm, primary measure and final point:
  1. `goal` − `shared`;
  2. `observation_goal` − `goal`;
  3. `action_table` − `observation_goal`;
  4. `state_list` − `action_table`;
  5. the archived agent `q_learning` at 0.05 − `action_table`.

  In `moves_by_goal`, comparisons 2, 3 and 5 add up seed by seed to `q_learning` − ACS2 r(g); the analysis checks it.
- **Comparisons at 100 steps,** whole agents, both measures: 6. ACS2 r(g) − ACS2; 7. ACS2 r(g) − `q_learning` at 0.05; 8. ACS2 r(g) − `acs_svl`; 9. `acs_svl` − ACS2.
  ACS2 and ACS2 r(g) are the own valuations of the two arms.
- **Predictions,** each part judged as supported, contradicted or inconclusive:
  - P1, MazeMA, final point, each arm: `observation_goal` has a mean success of at least 0.95, and comparison 2 is above zero. Reason: the two cells that share
    a rule there have different observations.
  - P2, `moves_by_goal`, no aliasing, 30k steps, mean over the nine mazes: comparison 2 is above zero, and its mean is larger than that of comparison 3.
  - P3, with aliasing, final point, each arm: comparison 4 is `worsens`.
  - P4, comparison 1 is `improves` in both groups, both measures and both arms.
  - P5, single goal at 300k steps, all starts at L: on each of the eight mazes without aliasing other than MazeMA the mean success of `shared` over its goals and
    seeds is at least 0.95; on MazeMA `observation_goal` − `shared` is above zero. Reason: with one goal ACS2 and ACS2 r(g) are the same agent, and r(g) ends at
    0.996 or higher on those eight mazes.
- **Readings,** fixed now:
  - "with the same rules and moves, separating goals raises success" only if comparison 1 is `improves` in both arms;
  - "what remains on MazeMA comes from sharing values over cells" only if P1 holds in both arms. If P1 is contradicted, that explanation is withdrawn;
  - "most of the mid-training gap to the table comes from sharing over cells" only if P2 holds; if comparison 3 is the larger one, the gap comes from quality
    weights and rule turnover;
  - "the state list loses with aliasing because of its values, not because of its own moves" only if P3 holds in both arms. It does not say which part of the
    valuation fails;
  - "in this implementation ACS2 works with one goal and fails with many" only if the first part of P5 holds;
  - when the arms differ, the sentence names the arm; a verdict that stands on one maze names it; `no clear effect` means not shown.
- **Views,** descriptive: every comparison per group and checkpoint; comparisons 1–5 on trainable pairs only; MazeMA's two cells as in `goal-value-baselines`, for every
  valuation; from the decision table, per maze and valuation, the share of cell–goal pairs whose best move is optimal, and for `state_list` the same share
  when V is read at the true next perception instead of the predicted one, which separates wrong predictions from wrong values; entries, bytes, CPU and
  memory per valuation; counts after Holm's correction over all intervals of comparisons 1–9.
- Everything else is post hoc and labelled so.

## Operational choices fixed before measurement

Use per-goal-reward-ablation/plan.json (SHA-256
7d9606634a9b114922c84c77d9acea358964ebe5e0e3ff27b590b3713684ac66)
including its protocol, geometry, names and training preset. Take the first complete
episode boundary at or past each target. Restrict this allocation to the 56 pilot
runs and 1,920 controls, 80 CPU-hours including attempts and reservations.
Compare every common archive field in binary64, checking build provenance separately
and excluding host, CPU model and times as in goal-value-baselines. Use its verified
per-pair supplement for older ACS2 rows. Stop on any other discrepancy.
Keep passive pilot success blinded.

Use the protocol's test weights and renormalize them after filtering. Primary is
the arithmetic mean over checkpoints within seed. Use paired two-sided marginal
95% t(19) intervals across seeds. Average available mazes equally within seed for
the time view and P2, including the paired difference of contrasts for its second
part. For P5 average eligible starts within goal uniformly, then goals equally
within seed, then seeds. Use the same rollouts for the test-block subset. List
empty subsets with missing means. Trainability includes observation equivalents.
For the single-goal equality check use separately owned streams with identical
initialization for shared and goal within cap, and check entries and rollouts.
For best-move shares use the policy probability of an optimal move including
rule-level ties and the uniform fallback. Use the same available predictions
when substituting true successors for the list.

Judge absolute thresholds by observed means. Inclusive cutoffs allow 1e-12
absolute error. For zero variance retain the raw mean and count absolute means
at most 1e-12 as zero (p = 1, otherwise p = 0). Signed predictions require the
interval wholly on the predicted side, the opposite sign contradicts them and
overlap is inconclusive. For group predictions the opposite verdict contradicts
and all other non-matches are inconclusive. No floor or too-easy exclusions.
Exclude from final verdicts only mazes with both means at least 0.99. Both signs
give mixed. At least half the eligible mazes in one direction with none opposite
give improves or worsens. Otherwise report no clear effect, or not assessed if
empty. Holm at 0.05 includes all 784 primary and final intervals, including
ceiling rows (28 mazes times two measures times 14 contrasts).
