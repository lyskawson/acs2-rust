# Wall moves in frozen policies

The [registration](registration.md) fixes the interventions, populations,
horizons, predictions and attribution criteria. The experiment reuses the
unchanged value-and-rule-sharing binary. New analysis reads only emitted
decisions and the registered successor graph. The score of a missing rule
is absent except for the explicit known_moves intervention.

## Run and reproduce

Use the repository root and the clean detached TU measurement revision
`f8a0c97e7576c95c7ac80f1059406667d5fb115f`. The start command is for a
fresh authorized WCSS study directory only. It submits the complete chain.
Never rerun it to inspect a completed delivery.

```sh
study=experiments/wall-move-control
python3 -B -m unittest discover -s "$study"
python3 -B "$study/launch.py" plan
python3 -B "$study/launch.py" start "$(/usr/bin/git -C "$PWD" rev-parse HEAD)"
python3 -B "$study/launch.py" status
```

The held build precedes 20 archive readers, one comparison gate, six
measurement arrays and one dependent analysis. Each array has 40 packs.
MazeE3, MazeE2 and MazeE1 have individual limits of 135, 75 and 38 minutes.
Other tasks share 52-minute packs within arm and seed. The 263 allocations
reserve 284 hours 10 minutes. The driver pins both archive manifests and checks
binary64 measurements and all overlapping decision bytes. A worker checks
each compressed decision file against the original before removing the
temporary uncompressed copy. The final job seals and verifies the delivery.
Use status after the last job finishes to record final-accounting.json.

## Tables and figures

Every table is generated together by the analysis dependency of the start
command above. For a table-only recomputation in a separate directory on a
WCSS compute node, keep the original receipts, runs, accounting and pinned
archives in place. The command below builds all tables once. Each command
in the index selects one result. All levels and differences are fractions.

Rules that specify the whole observation never anticipate a change for a
wall move, also with aliasing. The agent sees the eight adjacent cells, so
cells that look alike have walls on the same sides: the 28 mazes have 66
views shared by several cells and no mismatch, and the false-change shares
of full_observation and full_condition are zero. In Cassandra4x4, MazeE2,
MazeE3 and Woods1 such rules can still anticipate a change of view that does
not occur, when a move leads to another cell that looks the same. That move
changes the cell, so it is not a false change here.

The registration and the note column of the delivered tables say that
ungeneralized rules can anticipate false changes with aliasing. For false
changes as defined here, wall moves chosen by rules, that note is wrong. No
number depends on it.

```sh
export PYTHONPATH="$PWD/experiments/wall-move-control"
out=$(mktemp -d)/tables
python3 -B - "$out" <<'PY'
import sys
from pathlib import Path
from walks import ROOT, parent
from summaries import generate
generate(Path(sys.argv[1]), parent.read(ROOT / "build/binary.json"), parent.read(ROOT / "accounting.json"))
PY
```

| Command | Contents |
| --- | --- |
| `cat "$out/reproduction.csv"` | All original, both_open and known_moves levels against table A, including residuals. The replay and gate jobs derive reproduction.json from the archived decisions. |
| `cat "$out/counts.csv"` | Seed numerators and denominators before division. open_all and open_rules belong to rules_open. |
| `cat "$out/shares.csv"` | Both decision views. empty counts undefined run-checkpoint ratios. n counts contributing seeds. |
| `cat "$out/success.csv"` | Exact test success, original sampled success and their signed difference at each horizon. |
| `cat "$out/contrasts.csv"` | G1–G3, paired variant minus original, and eligible group fractions removed. |
| `cat "$out/parts.csv"` | Components of W1 and W2 by maze and group without aliasing, including descriptive views. |
| `cat "$out/predictions.csv"` | The registered primary components and joint verdicts. |
| `cat "$out/moves.csv"` | The eight valuations with the accepted move columns on 20 seeds. Individual last points retain their numeric steps. |
| `cat "$out/C.csv"` | Optimal move probabilities on reachable pairs by twin goal, weighted by pairs or mazes, with the original action_table minus state_list decomposition. |
| `cat "$out/legacy-checks.csv"` | Maximum absolute errors against moves.csv and the final optimal_best rows of C for seeds 42–46. |

The same call writes shares.svg (expected decisions at L, all-decision
denominators) and contrasts.svg (percentage points at L). Both use the
common checkpoints only. The final point and primary mean include Woods14's
4M checkpoint. The registered primary is the mean within each run followed
by equal maze weights within seed. An empty denominator contributes no
ratio. Intervals require 20 valid seeds. The two tabular valuations have no goal_rule field value.

For the five-seed C check, the original implementation accumulates seeds
inside each maze before weighting. The new implementation adds the
weighted terms per seed. The largest floating-point difference was
1.23e-15 or less. Accumulating in the original order reproduces all eight
reference rows exactly. The fraction removed is computed directly from
the two unrounded group contrasts. Ratios for very small denominators
can be sensitive to the order of summation.

Verify a local copy with the Lustre manifest SHA-256 and a fresh destination.
The baseline verifier checks every member and extracts the tables and
accounting. The archive retains per-run receipts, measurements and compressed
decisions. Copy final-accounting.json separately after the allocation closes.

```sh
python3 -B experiments/goal-value-baselines/delivery.py "$delivery" "$sha" "$destination"
```

## Post hoc analysis of remaining differences

The post hoc command reads the pinned delivery manifest and verifies each
compressed decision stream on WCSS. It requires fresh post hoc output paths
and the detached TU clone. It writes `~/tu_runs/wall-move-control/posthoc.csv`
beside the original tables directory. The ten readers and one dependent
reduction reserve 3.5 CPU-hours. Use status after the last allocation ends.

```sh
study=experiments/wall-move-control
python3 -B "$study/posthoc_jobs.py" start "$(/usr/bin/git -C "$PWD" rev-parse HEAD)"
python3 -B "$study/posthoc_jobs.py" status
```

All post hoc rows use fractions at L. The table gives paired seed means
and marginal 95% t(19) intervals with the same checkpoint and maze weights
as the original study. The empty column counts omitted maze, seed and
checkpoint ratios. Each of the following measures is descriptive and
post hoc.

- `no optimal/rules` counts decisions by rules in original full_condition
  with no rule on any distance-reducing action, divided by decisions by
  rules. A zero score still covers that action. The `known` difference is
  full_observation with both_open minus full_condition with known_moves.
- In the two `OG ties by moves` differences, observation_goal chooses
  uniformly among tied best actions. Subtract full_observation with its
  original rule weights in the corresponding variant. Opening only rule
  decisions preserves the uniform fallback over eight for random decisions.
- `at zero/all` and `above zero/all` split original observation_goal false
  changes by the winning score and divide by all expected decisions.
  `at zero/false` divides the first count by all false changes.
