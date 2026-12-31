# Wall moves in frozen policies

## Scope and prior information

Use the [value and rule sharing registration](../value-and-rule-sharing/registration.md)
unchanged for training, configuration, arms, seed streams, choice, valuations,
pair splits, mazes, aliasing groups, limits L, checkpoint targets and episode
boundaries. Repeat its many-goal assignments (both arms, 28 mazes, seeds 42–61,
1,120 runs), retaining its MazeMA check. Set decision_targets to all targets.
Only the frozen test policy changes. These seeds have been used before.
[Value-sharing diagnostics](../value-sharing-diagnostics/) table A already
reported both_open as no_wall on the nine non-aliased mazes through 30k,
and wall_rule_share (coverage of wall actions). The separate interventions,
decision shares, later intervention results and the analysis with aliasing
are new. This is a within-sample mechanism check.

## Decisions and outcomes

Use observation_goal (OG), full_observation (FO) and full_condition (FC),
each with values by observation and goal. A wall action has the same successor
cell in the geometry, regardless of observation. With no matching rule
anticipating change the decision is random. Otherwise it is by rules, even
when the maximum is zero. Maximize the accepted score and weight ties by
winning rules. A false change is a wall action chosen by rules.

| Variant | Random | By rules |
| --- | --- | --- |
| original | uniform over eight | unchanged |
| random_open (test 1) | uniform over changing | unchanged |
| rules_open (test 2) | uniform over eight | maximize among changing actions with rules |
| both_open | uniform over changing | as in test 2 |

When test 2 has no eligible action for a decision by rules, draw uniformly
among changing actions and count the decision as blocked. Add known_moves
for FC only, using both_open with one zero-score candidate per missing
changing action. Include action_table only for original and both_open.
Compute exact probabilities of hitting the goal by L and by 100 steps from
each test start and average over the test pairs.

At L sum expected decision counts over test episodes within maze, stopping at
first arrival or L even on failure. Divide only after summing. On original
report random/all, false changes/by rules and /all, random wall/all and
by rules with maximum zero/all. On rules_open's own walks report blocked/by
rules and /all. Repeat with unit weight per distinct reachable nonterminal
cell–goal pair. Omit and count empty denominators at each reduction.
With aliasing even ungeneralized rules can anticipate false changes because
different cells can look alike. Include this warning with each such table.

## Summaries and decisions

Give per-maze and equal-maze within-seed group summaries by arm and point.
First average each run's checkpoint results for primary. Final takes each
maze's own last checkpoint. Retain Woods14's 4M for that maze and its run
mean and final, never for a common curve. Use two-sided marginal 95% Student
t(19) intervals over seeds 42–61. Pair all differences within seed.
For the four common variants compute G1 = OG − FC, G2 = OG − FO,
G3 = FO − FC and each contrast minus its original. Give 1 − variant/original
from group means only if the original interval excludes zero.

Test only the non-aliased group, primary at L, expected episode decisions.
Require strictly positive intervals for both parts in both arms.

| Prediction | Decision difference | Success difference |
| --- | --- | --- |
| W1, goals | random/all FC − FO | original G3 − random_open G3 |
| W2, observations | false changes/all OG − FO | rules_open G2 − original G2 |

All four positive intervals support the prediction. Any wholly negative
interval contradicts it. Otherwise it is inconclusive. For a supported
prediction call the difference removed if its remaining interval includes
zero, otherwise partly removed. Give the original and remaining differences.
Also show G3 in test 2 and G2 in test 1. If the other test shrinks the
absolute difference as much, the hypothesis does not identify its source.
There are no predictions for mazes with aliasing.

At 30k, 100k and final extend the accepted moves.csv columns and table C's
optimal_best by twin-goal class to all 20 seeds, for all eight valuations.
Keep both C weightings and its original action_table versus state_list gap.
Check seeds 42–46 against the original tables. Leave both archives unchanged.

## Execution and stops

Use a clean detached TU revision on WCSS, musl build, lem-cpu-normal and
a fresh wall-move-control directory on Lustre. Submit a held dependency
chain with a reproduction gate before any training. Recompute table A
original, no_wall and known_moves levels from archived decisions for both
arms, nine mazes, 20 seeds and 1k, 3k, 10k and 30k. Stop above 1e-12
absolute error. Pack short runs, reserve separate tasks for the longest
mazes, reduce within each task and aggregate after all measurements.
Allow up to 190 concurrent study tasks and 484 submitted account tasks.
Limit all attempts including reservations to 300 CPU-hours.

Check all measurement rows in binary64 against value-and-rule-sharing
with only its assignment, source, host and timing exceptions. Compare
decision rows with both archives wherever available (42–46 at 30k, 100k
and final, and 42–61 without aliasing through 30k). Stop on any mismatch.
Report exact minus sampled original success and stop on absolute group
mean discrepancy above 0.015 for either horizon. Stop on execution failure.
Verify the delivery on Lustre and the local compressed copy.
