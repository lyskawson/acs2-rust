# Shared population valuations

The [registration](registration.md) fixes the pair protocols, contrasts, predictions
and stopping point. The execute.py entry point only accepts the pilot and single-goal
control. The separate grid driver applies the authorization to the [frozen plan](plan.json).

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

## Multi-goal grid

Apply the [interpretive rulings](addendum.md) with the registration. The plan
retains its pre-approval status and digest. The stage2 manifests carry the
approval for 1,064 additional measurements within 220 cumulative CPU-hours.
The original STOP records, the 119-allocation ledger with one failed export
and the retained build from 7cda459 are pinned independently. Keep them intact.

The commands below document a single submission. Run only on the clean detached
TU clone. A second measurement attempt requires explicit authorization.

```sh
d=experiments/shared-population-valuations
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$d/grid_run.py" start "$revision"
python3 -B "$d/grid_run.py" status "$revision"
```

The held two-element scout array covers Maze4 seeds 43 through 47 in each arm.
All other arrays depend on success of the entire scout array. The analysis
depends on all measurement arrays. Release the scout only after recording the
last submission. Group packs with identical time limits and divide 190 slots
between these groups. Use the stage2 directory for assignments, submissions,
runs, logs, STOP.json and SUBMIT-STOP.json. Only STOP.json interrupts a running
process. Charge the old ledger plus the new allocations and reservations.

Check archive identity including all starts for seeds 42 through 46, using
the older ACS2 supplement where required. For later seeds both archive columns
must be null. The independent rollout records under values remain available.
The archive_excerpt.json.gz fixture contains checkpoint 1000 from eight
archives and one supplement. Each source is relative to tu_runs with its
original SHA-256. Regenerate on WCSS with archive_excerpt.py on standard output.
The gate uses the committed excerpt without network access.

## Analysis and delivery

The analysis reads the two verified goal-value-baselines deliveries and the
pilot manifest on Lustre. Keep multi-goal successes blinded through completion
of all measurement packs. Use the two own valuations at 100 and the archived
Q and list policies for comparisons 6 through 9. Use the new rollout records
and the archived Q records to renormalize test weights for the trainable view.
Average the available mazes equally within each seed at each checkpoint.
The time table gives descriptive paired intervals. The paired and intervals
tables contain the primary and final values, with the full family identified
by view=all. The groups table names every maze contributing either sign.
The parts, predictions, separating-goals and decomposition tables implement
the wording limits. The last table reports ratios of means.

Use moves for tie-weighted optimality among reachable pairs and two-cells
for first actions on the 11 conflicting MazeMA goals over all blocks.
The post-hoc-control-100 table alone removes unreachable starts from the
100-step single-goal means. The figures/index.html gallery links 28 SVG files.
Each shows both caps and both training policies on the same vertical scale.

Run the study tests from the repository root with the release test binary
available. Check any streamed tables directory with the one-argument form.
The three-argument form regenerates into a fresh directory on a compute node
and compares every output byte with the delivered tables.

```sh
python3 -B -m unittest discover -s "$d"
python3 -B "$d/grid_analysis.py" "$tables"
python3 -B "$d/grid_analysis.py" "$root" "$root/stage2" "$fresh"
python3 -B experiments/goal-value-baselines/delivery.py "$delivery" "$sha256" "$destination"
```

Seal after two matching generations. Stream each archive member through the
verifier and retain the compact tables and identity receipts alongside the
packed delivery. Verify the final accounting separately after the job ends.
