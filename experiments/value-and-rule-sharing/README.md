# Value and rule sharing

The [registration](registration.md) fixes the factorial value contrasts, the
rule-population contrasts, and the limits on interpreting success. The
[architecture section](../../docs/ARCHITECTURE.md#separating-value-sharing-from-rule-generalization)
describes the learner and results.

## Execution

Use the clean detached measurement revision in the TU clone on WCSS.
`grid.py plan` prints the complete derived schedule without submitting
anything. The 314 accepted packs retain their assignments and receive 1.3
times their old limits rounded up to minutes. The 56 seed-42 packs take the
same multiplier on the corresponding pilot allocation. Four scout packs
cover MazeMA and Woods100, both arms and seeds 43–47. Five scout packs cover
the 15 fixed-goal checks. The build remains held until every dependency and
reservation is recorded. Later arrays need the complete scout; analysis
needs all the measurement arrays.

```sh
study=experiments/value-and-rule-sharing
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$study/grid.py" plan
python3 -B "$study/grid.py" start "$revision"
```

The two study STOP files and the submission ledger live under
`~/tu_runs/value-and-rule-sharing`. A run is complete when its receipt
records the original archive digests, the exact-file comparison and the
new output digests. Measurements cannot be submitted again without
approval. After the final allocation ends, `grid.py status` writes the
final CPU ledger. Read in-flight scheduling progress directly from SLURM
while the analysis seals the result tree.

## Records and tables

`measurements.jsonl` retains the previous five policy records and the
corresponding archive columns. It adds three policy records, per-checkpoint
model measures and the exact-check evidence. Added policy stream indices
5–7 identify `observation`, `full_condition` and `full_observation`.
`decisions.jsonl` appends their scores, their tied-rule counts and the
goal-coordinate share of each move's tied rules for the four main
valuations. A null share denotes an unavailable rule score. The analysis
weights goal and optimal-move shares by the same rule ties used for choice.
It allocates tied best moves fractionally for the most-common-move view
and uses the uniform policy when no rule proposes a change.

`paired.csv`, `intervals.csv` and `groups.csv` cover the primary and final
measures at L. `time.csv` and `maze-time.csv` contain the checkpoint views.
`accepted-*.csv` copies the two earlier contrasts from their checksum-verified
tables. `parts.csv` and `predictions.csv` give the registered judgments.
`mazema-levels.csv` pairs the accepted one-goal summary with the many-goal
study arms. `moves.csv`, `two-cells.csv`, `knowledge-crossings.csv` and
`resource-totals.csv` contain the respective diagnostics. The `figures` and
`model-figures` directories have one plot per maze and an HTML index.

Verify the delivered tar file and each member with the baseline delivery
verifier using the manifest digest from Lustre. Transfer the final accounting
separately after the analysis allocation closes.
