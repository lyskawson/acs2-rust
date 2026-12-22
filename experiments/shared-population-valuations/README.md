# Shared population valuations

The [registration](registration.md) fixes the pair protocols, contrasts, predictions
and stopping point. The execution entry point only accepts the pilot and single-goal
control. The [replication plan](plan.json) has no authorization or execution path here.

## Learning and evaluation

The [learner](../../acs2-agents/src/shared_population_valuations/mod.rs) uses one
population and one action stream. Keep the pre-ALP match formation for the original
training counters. Recompute matches after all insertions and removals. A child
retains its parent's index only until new rows are copied, before removing victims.
Only accepted children acquire rows. The shared arm updates r and ir in the classifier.
The goal arm keeps passive shared values outside classifiers. The goal store uses the
original dense representation. Observation-goal entries use sorted sparse vectors
and intern the full ten symbols at training writes. The list and table store full
perception keys. All lookups during evaluation are read-only.

The [runner](../../acs2-measure/src/runner/shared_population/mod.rs) writes one
measurements.jsonl per run. Its archive field uses the original checkpoint writer
for multiple goals. Frozen decisions are cached by perception. Every rule-based
move still shuffles all eligible rules, including in ties between rules for the
same action. The table and list break ties uniformly by action. Start each cap and
valuation with a fresh generator per block and checkpoint. The own L test repeats
stream 3 and checks the cached rollout against the archive writer. Otherwise use
1000 + twice the valuation index + the extended-cap indicator. For the fixed-goal
control initialize the two equivalent policies separately with the same stream
number. Compare every shared and goal entry in bits and both full action paths.
The test-block subset reuses those paths. The stored unfiltered scores cover the
entire evaluation set. Use control-goals.csv for filtered means and exclusions.csv
for their denominators together with the original geometry.

In decisions.jsonl the order of scores is shared, goal, observation_goal,
state_list, action_table. A null means unavailable. The first three tie counts
give numbers of rules attaining each action's score. Prediction and true successor
observations store the eight sensor token bytes. Distances use the true transition.
Each file belongs to the assignment in its sibling intent.json. The two extra
blocks for MazeMA preserve first actions for the two-cell view.

Resources report cumulative CPU inside individual value updates and per-checkpoint
rollout CPU. ALP, inheritance, cache construction, archive diagnostics and output
belong to the common process. Logical value bytes exclude allocator overhead,
unused capacity and shared classifier structure. RSS is the high-water mark of
the whole process. In costs.csv pack_seconds repeats within each job. Deduplicate
allocations by JobIDRaw for billing.

## Execution and audit

Use the clean detached measurement revision in the TU clone. The commands below
document the one authorized submission. Never restart it for completed runs.

```sh
d=experiments/shared-population-valuations
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$d/execute.py" start "$revision"
python3 -B "$d/execute.py" status "$revision"
```

All arrays depend on the held build in the same submission. The results job
requires all arrays, recomputes tables twice and packs on Lustre. Each control
task gets every sixtieth assignment in task, sorted goal and seed order. The
60 packs each cover all 28 mazes, with five MazeMA runs. Submission failures
write SUBMIT-STOP.json and prevent new starts. Worker failures write STOP.json,
which also interrupts running measurements. Compare the original rows and the
verified per-pair supplement for older ACS2 archives using the baseline identity
routine. Require empty one-sided key sets.

For delivery use the baseline streaming verifier with the externally checked
manifest digest and a fresh destination. Transfer final accounting separately
after the packing allocation ends. The forecast scales each pilot allocation
by the same arm's archived seed-to-42 allocation ratio. Use the larger of pilot
and maximum forecast per maze and arm, multiply by 1.80, add 120 seconds and
round up to a minute. Allocate MazeE1 through MazeE3 individually and group
up to five consecutive seeds on other mazes. Each pack gets the sum of its
limits. Rebuild the proposed plan with forecast.from_forecast and forecast.encode
from the verified forecast.csv and build/binary.json.

The original export used goal for both the fixed coordinates and the policy
column. The separate reduction at a42248d requires the exact stopped ledger,
original binary and failure records. It accepts completed inputs only and
does not submit any measurements. The original STOP files remain in place.
Use fixed_goal for coordinates and goal for success in control-goals.csv.
The cumulative ledger is reduction/final-accounting.json. Its prior_failures
field covers the failed export and its records include both submissions.

```sh
python3 -B "$d/reduction.py" start "$revision"
python3 -B "$d/reduction.py" status "$revision"
```
