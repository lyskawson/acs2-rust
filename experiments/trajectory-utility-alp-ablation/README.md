# ALP in trajectory-utility copies

[The pilot registration](plan.json) fixes the learning steps, references, causal
contrasts, dose check and reporting rules. The two new arms use Random goal with
λ = 1/2. Their names are `acs2tuher_random_goal_values_only` and
`acs2tuher_random_goal_episode_goal_alp`. The control is
`acs2tuher_random_goal`.

The CLI accepts the arm names or `--tu-copy-update full`, `values_only` or
`episode_goal_alp` with the Random goal agent. `--tu-alp-diagnostics` adds the
route and ALP counters, population counts and the existing goal-reach and
write-distance records. The registered command also supplies `--per-start`
and `--second-test-cap 100`. The replay fields still count an episode-goal ALP
draw as a full ALP-and-RL draw. The new `tu_alp.learning_steps` fields identify
its distinct step and count empty values-only sets separately.

## Pilot execution

Run the driver on WCSS from the clean `~/acs2-tu` checkout at the pinned
measurement commit. Create the empty study directory under the `~/tu_runs`
symlink to Lustre first. The driver binds each allocation to the registration,
records the grant and disk snapshots, and runs `sbatch --test-only` before
submission. It checks all 140 source checksums directly in the prior 6a WCSS
archive. The full-step controls depend on the build, and the 56 new-arm
allocations depend on the entire full-step control wave. The full controls
compare all checkpoints and pair records directly against 6a in binary64.
An identity difference or a worker failure records STOP and prevents the
dependent allocations from running.

```bash
cd ~/acs2-tu
CODE=experiments/trajectory-utility-alp-ablation
python3 -B "$CODE/pilot.py" submit "$(git rev-parse HEAD)"
python3 -B "$CODE/pilot.py" status
```

The submit receipts bind job IDs, allocation limits, commands and checksums.
A failed attempt keeps its STOP record, outputs and CPU charges. After a
recorded infrastructure failure, use `pilot.py retry-infrastructure <commit>` from the pinned
checkout after every accepted job reaches a terminal state. This command
archives the failed attempt, carries its spent CPU forward, and reuses a
completed build with its original provenance. It requires a
separate recovery if any measurement completed. The driver leaves unfinished
submission intent in its receipt for reconciliation against the scheduler.

Pull and verify the completed study copy against the WCSS checksums before
finalizing. From the local checkout, with `ARCHIVES` set to the local original
archive root, run the following. The finalizer also checks against the original
6a archive files selected by the registered index and includes no new-arm
success summary.

```bash
CODE=experiments/trajectory-utility-alp-ablation
RUNS="$ARCHIVES/trajectory-utility-alp-ablation"
python3 -B "$CODE/finalize.py" "$RUNS" "$ARCHIVES" "$RUNS/6a-inputs" "$RUNS/pilot-summary"
python3 -B -m unittest discover -s "$CODE" -p 'test_*.py'
```

The finalizer exports pilot summaries and [the final registration](final-plan.json).
The grid has five waves, with a held dependency gate linking each adjacent
pair. The generated `wave-cells.csv` lists the allocation limit for each run,
and the final registration records its checksum and includes gate reservations.
The 1,064 remaining runs require explicit approval and a CPU-hour limit and
will use the pilot binary.

## Grid execution

The registered cap is 1200 CPU-hours including the pilot, all grid allocations
and outstanding reservations. From the clean WCSS TU checkout at the gated
operations commit, run:

```bash
cd ~/acs2-tu
CODE=experiments/trajectory-utility-alp-ablation
python3 -B "$CODE/grid.py" advance "$(git rev-parse HEAD)"
python3 -B "$CODE/grid.py" status
```

`advance` submits as many successive waves as the account has room for.
Run it again when capacity opens. It checks Lustre and the grant before each
wave, and the grant and the scheduler's test submission before each actual
submission. It checks the SHA-256 of the existing pilot binary. Each held gate
depends on all arrays in its wave and is released after the next wave's arrays
are linked to it. The entire chain uses the same operations commit.

The driver stores assignment and submission receipts, quota readings, per-run
process resources, checkpoint hashes and accounting under `grid/` on Lustre.
Admission progress goes to `grid/advance.log`. Slurm receipts capture exit
codes, stdout and stderr separately. A read with scheduler diagnostics or an
invalid response is retried up to three total attempts, a minute apart.
An ambiguous change is reconciled against Slurm before any further action.
Worker failures set STOP and cancel pending gate jobs belonging to the study.
A worker checks STOP before launching the binary.
For a scheduler failure, run `status` to capture the failed allocations and
cancel pending gates. For an unresolved submission intent, verify the job in
Slurm and run `grid.py reconcile <assignment> <job-id>` to attach its ID to
the saved receipt.

After a STOP, obtain terminal accounting with `status`. For an approved retry,
run `grid.py recover <operations-commit> <first-submission-job-id>` from the
clean WCSS checkout. It verifies successful allocations and their checkpoint
files, then moves the whole stopped attempt to `prior-grid-attempts/`. The
next `advance` counts CPU charges from every attempt, keeps the archived
successful runs and submits the remaining cells at their registered limits
and wave positions. Copy and verify the stopped archive before analysis.

## Registered outputs

Copy the grid directory back from Lustre and compare the file checksums before
analysis. Use the same archive root as the pilot. The analysis verifies the
grid ledger against Slurm accounting, the pinned pilot binary, the per-run
receipts and all checkpoint files. It repeats the full-step identity check
against the original 6a archives before using the pilot as the descriptive
100-step comparison.

```bash
CODE=experiments/trajectory-utility-alp-ablation
RUNS="$ARCHIVES/trajectory-utility-alp-ablation"
python3 -B "$CODE/registered_results.py" "$RUNS" "$ARCHIVES" "$OUT"
uv run --project tools python -B "$CODE/registered_figures.py" "$OUT" "$OUT/figures"
python3 -B "$CODE/check_registered_outputs.py" "$OUT"
```

The analysis writes the maze-level paired comparisons, eligibility labels and
group counts, time and distance views, dose check, learning diagnostics,
descriptive curves and process costs. The 100-step comparison tests contrast 3.
The full step at 100 uses the five pilot seeds. Knowledge and trial success
are plotted on the registered checkpoints. The figures include S+1 and the
archived full-step evidence. Each new arm's per-maze cost summary uses all
20 seeds. The per-run table preserves pilot and grid provenance. Full-step
costs are summarized separately for the archive and the five pilot seeds.

Repeat the analysis and figures in a fresh directory, then pass that directory
to `check_registered_outputs.py --compare` for the byte-for-byte output check.
