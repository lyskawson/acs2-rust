# Value and rule sharing

## Questions and protocol

Complete the 2 × 2 design for sharing a rule's value across observations and goals.
Measure what generalizing the rules contributes when values already distinguish
observations and goals. In the first comparison the rules and moves are shared.
In the second comparison only the moves are shared.

Use the notation, mazes, aliasing groups, training arms, pair protocols, caps,
hyperparameters, budgets, checkpoint targets, episode boundaries, rule changes,
and choice of [shared-population-valuations](../shared-population-valuations/registration.md).
The many-goal grid has 2 arms × 28 mazes × seeds 42–61, or 1,120 runs.
The registered measures use the test block at the maze's registered cap L.
The primary measure averages all checkpoints within seed. The final point is
the last checkpoint. Every added policy is passive in both arms. Its learning
neither drives actions nor mutates the main rules, values, counters, or streams.

## Value and rule definitions

| | Shared across observations | Separate observations |
| --- | --- | --- |
| Shared across goals | shared, r | observation, r(o) |
| Separate goals | goal, r(g) | observation_goal, r(o,g) |

For a rule, `observation` stores one r per eight-symbol observation o. After
ALP it writes o for every surviving and newly inserted rule in [A]. The target
is ρ + γ·max q·r, with the maximum reading o′ in M(p′) after ALP and admitting
rules that anticipate change. A terminal step uses ρ. A truncated step
bootstraps. Covering starts at zero, children copy, absorption preserves the
existing entries, and removal takes the entries along, as for
`observation_goal`. Use the same rule choice with the new entry.

Both additional rule populations learn from every training step with the
main configuration, ACS2 ALP followed by RL. `full_condition` fills the
condition with the ten symbols of the perception at covering and keeps one r
per rule. `full_observation` fills the eight observation symbols at covering
and leaves the goal general. The ALP input of this population has eight
attributes. Conditions and marks contain no goal coordinate. A rule keeps one
r per goal. Effects, quality, marks, unexpected-case children, equality
before insertion, removal below θ_i and copied values follow ACS2. Both choose
the matching change-anticipating rule with largest q·r·numerosity, shuffling
the candidates as in `goal`, with uniform action fallback if none qualify.
All three new valuations use their own evaluation streams at L and 100.

## Exact checks and identity

On a deterministic maze, run a verification instance of `full_condition`
with quality 1 and no-change rules admitted to the bootstrap, on the same
training steps as `action_table`. Check the values in binary64, including
the default zero for missing actions. With one fixed goal check the
`full_condition` and `full_observation` rule fields in order, matching the
projection to the eight observation attributes and comparing the goal's entry,
then compare complete evaluation action paths on a common stream.

Use only the 15 seed-42 fixed-goal MazeMA assignments from the accepted
control for single-goal verification. Check `observation` and
`observation_goal` entry by entry and path by path on a common evaluation
stream, and verify all old results against the original control files.
For the reported single-goal levels use the accepted 300k control.

Verify each many-goal run against the original accepted pilot for seed 42
and stage2 for seeds 43–61. Require identical binary64 values and exact
structure for the five old policies at both caps, the archive, counters, rule
counts, entries and decision tables. Only the assignment record, commit,
source state, host, CPU model, times and CPU can differ. Stop on any other
difference. Archive inputs are read-only.

For seeds 42–46 at 30k, 100k and the final point, add the three new scores to
the decision table. For each of the four main valuations give the share of
a move's tied winning rules that specify a goal coordinate. Give rule count,
reliable rule count and archived knowledge on the same concrete-goal
transitions at every checkpoint for all three populations.

## Registered comparisons and predictions

All comparisons below are paired at L within arm, seed and maze. Judge the
primary measure and the final point per arm and group.

| Contrast | Difference |
| --- | --- |
| F1 | observation − shared |
| F2 | observation_goal − observation |
| F3 | goal − observation |
| F4 | (observation_goal − goal) − (observation − shared) |
| G1 | observation_goal − full_condition |
| G2 | observation_goal − full_observation |
| G3 | full_observation − full_condition |
| G4 | full_condition − action_table |

Show the accepted `goal − shared` and `observation_goal − goal` results
unchanged. Check within each seed that G1 = G2 + G3 and that G1 + G4 =
`observation_goal − action_table`.

Use the statistics, standard ceiling, group verdicts and inclusive
thresholds with absolute tolerance 1e-12 from the accepted registration.
Use the paired two-sided marginal 95% t(19) interval across seeds.
For zero variance preserve the raw mean and count absolute means at most
1e-12 as zero. Group verdicts use both signs for mixed, at least half the
eligible mazes in one direction with none opposite for improves or worsens,
and otherwise no clear effect, or not assessed for an empty set. For the
final point exclude the mazes with both comparison means at least 0.99.
For F4 the final-point ceiling uses `goal` and `observation_goal`.
F4 group verdicts use positive and negative in place of improves and worsens.
F4 has its registered reading at 30k, with equally weighted maze differences
within each seed and arm. Its primary measure alone does not support a reading.

| Prediction | Parts tested in each arm |
| --- | --- |
| P1 | F2 improves in both groups and both measures |
| P2 | F3 improves in both groups and both measures |
| P3 | F3 above zero on MazeMA at the final point |
| P4 | F4 above zero at 30k across mazes without aliasing |
| P5 | G3 improves in the primary measure without aliasing |
| P6 | G1 above zero at 30k across the nine mazes without aliasing |

A signed interval fully on the predicted side supports the part. An interval
fully on the opposite side contradicts it. Other intervals are inconclusive.
A matching group verdict supports, its opposite contradicts, and other
verdicts are inconclusive. A prediction holds only if every part in both arms
is supported. A contradicted part contradicts the prediction. Otherwise the
prediction is inconclusive.

A rule with no goal coordinate has the same r(o) across goals for that
observation. Rules with a goal coordinate can rank moves differently and
may contribute a positive F1. No prediction applies to F1 or to F4 on aliased
mazes. A goal coordinate affects neither the transition nor its effect.
A goal-specific rule learns from visits with that goal and needs 32 correct
uses to become reliable. G2, G4 and the rule comparisons under aliasing are
open questions.

## Readings

- Say separating goals raises success also with separate observations only
  where F2 improves in both arms. The unrestricted reading requires P1.
- Say separating goals matters more than separating observations where F3
  improves in both arms. The unrestricted reading requires P2. Withdraw
  the claim of predominant conflict between goals in a group where F3 fails
  to improve.
- Say separate observations suffice on MazeMA with one goal and fall short
  with many only if P3 holds. Give the levels of all four policies under both
  goal settings.
- Say separating observations pays off mainly after separating goals only
  if P4 holds, only without aliasing and at 30k. Show F1 beside
  `observation_goal − goal`.
- Give the size of every F1 improvement.
- Say generalizing the rules still raises success with separate values only
  where G1 improves in both arms.
- Attribute the benefit to one model for all goals where G3 improves in both
  arms and G2 does not. Where both improve, name both.
- Attribute a cost to ACS2's own rule learning where G2 worsens in both arms.
- Attribute the loss against the table to what is left without generalization
  where G4 worsens in both arms.
- Read a null verdict as an effect that was not shown. Give rules and
  knowledge beside success. With aliasing, state that the best success
  achievable with this perception is unknown.
- Name the arm for arm-specific results and the maze for a verdict supported
  by one maze.

## Descriptive views

Report all policies and populations by group and checkpoint and by maze in
figures. Form each factorial main effect as the mean of its two simple
effects. Show F1–F4 and G1–G4 at every checkpoint and on trainable pairs,
renormalizing the test weights. Show first moves in the two MazeMA cells
from the accepted protocol for the new policies. For each policy give the
tie-weighted probability of an optimal best move on reachable cell–goal
pairs, the share of a cell's goals assigned to its most common best move
(with fractional allocation for ties), and the share of cell–goal pairs with
no positive move score. Give the share of choices won by rules naming a
goal coordinate. Report the four value levels on MazeMA's test pairs at
300k in the accepted one-goal control and at the final many-goal point.
Give model measures by checkpoint and the first checkpoint at knowledge
at least 0.95. Give the new policies at 100 steps and entries, bytes and CPU.
Report Holm counts for the new family of 896 marginal intervals (eight
contrasts × 28 mazes × two measures × two arms, including ceiling rows).
Label all other analyses post hoc.

## Execution

Use the approved packing from the accepted plan at 1.3 times its limits,
rounding up to the scheduler's minute resolution. Add packs for seed 42.
The scout contains both arms, one maze in each aliasing group, and seeds on
each side of 46/47. Run the exact maze checks with the scout. Submit the full
dependency chain together. The rest depends on the scout and the analysis
depends on all measurements. Keep new policy success blinded until the grid
is complete. Use the TU clone on WCSS and a separate Lustre study directory
with its own STOP records and ledger. Allow up to 190 study jobs at once
and 484 submitted tasks across the account. Charge all attempts and
reservations to a maximum of 280 CPU-hours. A measurement repeat requires
the author's consent.
