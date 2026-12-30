# Post hoc, descriptive value-sharing diagnostics

All seven tables describe associations. No diagnostic is registered or supports
a causal interpretation. Read-only inputs are the checksum-pinned deliveries of
[shared-population-valuations](../shared-population-valuations/) and
[value-and-rule-sharing](../value-and-rule-sharing/), including their geometry,
splits, budgets and streams.

Run from the repository root. The post hoc, descriptive grid requires a fresh
study directory on Lustre and the clean detached TU clone on WCSS.

```sh
study=experiments/value-sharing-diagnostics
python3 -B -m unittest discover -s "$study"
python3 -B "$study/dispatch.py" plan
python3 -B "$study/dispatch.py" start "$(/usr/bin/git -C "$PWD" rev-parse HEAD)"
python3 -B "$study/dispatch.py" status
```

For these post hoc, descriptive results, `start` submits one held build,
20 packs of 18 runs and one dependent analysis. It releases the build only
after recording all submissions. Total reservation is 5.25 CPU-hours.
The optional many-goal assignment field `decision_targets` replaces the default
decision schedule. It contains only evaluation targets. No learning or action
selection code reads the field. The short assignments retain the original
MazeMA check on seed 43. The workers compare all measurements including the
added models and policies, omitting only the original identity exceptions,
and compare the overlapping decisions byte for byte. A mismatch or an absolute
group discrepancy above 0.015 for an original policy stops delivery.

The analysis worker of `dispatch.py start` calls `tables.generate` once for
all seven post hoc, descriptive CSVs under `~/tu_runs/value-sharing-diagnostics/tables`.
It then calls the baseline delivery sealer. Run `status` after completion
to write the final allocation ledger. Verify the compressed copy with
`python3 -B experiments/goal-value-baselines/delivery.py DELIVERY MANIFEST_SHA OUT`.

| Post hoc, descriptive table | Source and units |
| --- | --- |
| A.csv | `frozen.wall_table` uses each short worker's finite-horizon hitting probabilities on test starts. The reference column always uses original full_observation. The share removed uses both policies with walls excluded. The wall denominator includes all self-loop actions over distinct cell–goal pairs within each maze. |
| B.csv | `Panel.fixed` gives one minus many at L. Its one_valuation column records observation = observation_goal and goal = shared. Average starts per eligible control goal, then nonempty goals per maze. Equal steps minimizes absolute distance from the last many-goal budget divided by walkable cell count. Counts use paired maze intervals. |
| C.csv | `pairs.twin_rows` uses test success at L and optimal best moves on all reachable pairs. Each pair weighs one or the reciprocal of its maze's pair count before conditioning on the goal class. Contributions divide class sums by whole mass. Gap shares divide contributions by the whole gap. |
| D.csv | `pairs.random_walk` counts paths with an absorbing goal and checks the exact registered fraction at L. |
| E.csv | `Panel.contributions` gives untrainable pairs at L with original group weights, random levels and recorded seed means. Both parts of each G difference retain the original denominator and sum to the accepted all-pair value. |
| F.csv | `Panel.curves` gives both horizons on shared checkpoints and each maze's own final point. |
| G.csv | `Panel.stored` averages final entries and within-seed goal/action_table ratios per maze, then summarizes the ratios across mazes. |

Post hoc, descriptive levels and shares are fractions. Unless the table specifies
pooling, each maze has equal weight. Each interval uses the 20 seed values
(42–61), paired for differences, with a two-sided 95% Student t interval on
19 degrees of freedom. Optimal best moves use seeds 42–46 only.

For the original post hoc, descriptive delivery the first analysis stopped
after A because it looked up fixed-goal controls for seeds above 42 in the
many-goal continuation. All 1,920 controls belong to the initial delivery.
The corrected `dispatch.py start` uses that source for every seed.
Only the pinned failed export can use `finish.py start COMMIT` and
`finish.py status COMMIT`. This path verifies the earlier ledger and binary,
recomputes A byte for byte, and adds B–G without launching any measurements.
The combined ledger is `reduction/final-accounting.json`.
