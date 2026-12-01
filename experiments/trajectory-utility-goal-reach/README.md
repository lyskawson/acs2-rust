# Reached and unreached goals in trajectory utility copies

The study compares reached and unreached TU goals on nine mazes without aliasing, using
seeds 42–61, two evaluation caps and cumulative replay counters. The [architecture
section](../../docs/ARCHITECTURE.md#reached-and-unreached-goals-in-trajectory-utility-copies)
reports the registered results and dose differences.

## Registration and pilots

- [`plan.json`](plan.json) registers four arms, their counters, contrasts 1–3 and G1–G4.
  The first full seed-42 pilot measured 36 cells after an earlier stopped pilot attempt.
  [`final-plan.json`](final-plan.json) records the first pilot's forecast. Both plans
  remain part of the registration record.
- [`dose-control-amendment.json`](dose-control-amendment.json) adds the matched arm,
  calibrates its nine fallback probabilities from the first pilot at 100k, distinguishes
  reward-carrying writes from all value writes, and registers contrasts 4–5 and G5–G6.
  [`amended-final-plan.json`](amended-final-plan.json) at `3799a60` pins the amended pilot
  inputs and grid allocation limits. Its SHA-256 is
  `66f54ae96a40fb7282416421d75be3671496cf51c935772b173cb7457b6c7ebf`.
- Only the 45 full seed-42 runs in `dose-control/` enter the 900-run analysis alongside
  the 855 runs for seeds 43–61. The retained measurement executable is
  `dose-control/binary/acs2-measure` in the run directory, built from `7ca347d` with
  SHA-256 `6dec0a04e205564bcd15c45bf1065c05e5281b4397cdee76c35d641e7b74d1c7`.

## Submission and accounting

The first submission reached the 500-job account limit. Fourteen arrays covered 460
cells. With seven MPX jobs, adding the 40 cells of array 15 would have meant 507 jobs.
`sbatch --test-only` refused it. The STOP left 38 failed and 422 cancelled tasks,
with zero completed results and 338 charged CPU-seconds. Its records remain in `grid/`.

The approved retry is in `grid-restart/`. The first wave contained 420 tasks in arrays
01–13. The second wave contained 435 tasks in arrays 14–25. Each array used at most
40 slots and an `afterok` dependency on its predecessor, with the approved exception
between arrays 13 and 14. The controller had purged the predecessor after
`MinJobAge = 300 s`. SSH approval was temporarily unavailable because of a usage limit
when wave one finished. The user authorized release based on `sacct` and the 190
bit-identical archive controls in wave one. `wave-two-predecessors.psv` preserves all
420 `JobIDRaw`, `State`, `ExitCode` and `End` records. All are `COMPLETED`, `0:0`, with no
timeouts. The last record by end time is
`6468553 | COMPLETED | 0:0 | 2026-11-29T23:09:04`. `wave-two-release.json` binds that
reading to the submission. Array 14 has no scheduler dependency and arrays 15–25 use
`afterok` on the previous array. The budget and account check immediately before wave
two recorded 56.14 CPU-hours committed and 442 of 500 jobs including the new wave.

[`grid_run.py`](grid_run.py) verifies the registration and retained binary and submitted
wave one. Its `submit 2` action submitted nothing. Its accounting step,
`wave_one_finished`, wrote `wave-one-accounting.psv` on the cluster at 09:29:10 on
30 November, and Slurm accounting records no submission between the end of wave one
and the release of wave two. The action requires a completed first wave and sets
`afterok` on its last array, a dependency Slurm refuses once it purges the finished
job after `MinJobAge = 300 s`. Wave two ran through
[`admit_wave_two.py`](admit_wave_two.py), which
implements the approved exception, checking predecessor accounting, grant, account quota
and cumulative CPU commitment before submission. The archived command lines and the exact
script versions used by Slurm remain in the run directory. `grid_run.py --runs "$RUNS"
check` is a local registration and accounting check. Its `submit`, `worker`, `collect`
and `status` actions and the wave-two release are cluster operations. A failed task or
timeout triggers STOP. A retry or new CPU limit requires user approval.

Slurm charged 10,114 CPU-seconds across both pilots, 338 for the stopped submission,
80,534 for wave one and 21,400 for wave two. The cumulative total was 112,386 seconds
(31.218333 CPU-hours) out of 150 hours, with zero reservations left. Charge is deduplicated
by allocated `JobIDRaw` across accounting snapshots. Cancelled slots that share an
unallocated array ID contribute zero. Raw results have two verified copies, on WCSS and
locally. `cluster-sha256.txt` inventories 10,316 files of the completed grid. Large
transferred files in the local copy use gzip; hashes are taken over the decoded bytes.

## Reproduction from archived files

Run from the root of this checkout. `RUNS` is the study's archive directory containing
`grid`, `grid-restart`, both pilots and the historical `stage2-restart-operations` bundle.
`ARCHIVES` contains the pinned ablation, 6b and pair-decision archives. The historical
bundle is read for its checksums and the committed drivers perform every computation.
Choose a fresh `OUT` outside the checkout. Use the same plotting stack for byte comparison. The archived rendering used
Matplotlib 3.10.8 and the same fonts and rendering libraries as the local replay.

```bash
RUNS="$ARCHIVES/trajectory-utility-goal-reach"
CODE=experiments/trajectory-utility-goal-reach
mkdir -p "$OUT"
python3 -B "$CODE/receive_grid.py" --grid "$RUNS/grid-restart" verify
python3 -B "$CODE/verify_grid.py" verify --runs "$RUNS" --archives "$ARCHIVES" \
  --recorded-operations "$RUNS/stage2-restart-operations" --output "$OUT/evidence"
python3 -B "$CODE/analyze_grid.py" --runs "$RUNS" --archives "$ARCHIVES" \
  --evidence "$OUT/evidence" --output "$OUT/analysis"
python3 -B "$CODE/figures.py" --analysis "$OUT/analysis" --output "$OUT/figures"
diff -rq "$RUNS/stage2-evidence" "$OUT/evidence"
diff -rq "$RUNS/stage2-analysis" "$OUT/analysis"
python3 -B -m unittest discover -s "$CODE" -p 'test_*.py'
```

Receipt can also list the missing manifest entries as NUL-separated paths (`list`) and
verify incoming files from a gzip tar stream as they are written (`receive`). The local
verification above is read-only. Identity verification checks 360 control runs before the
analysis, covering both archived caps for Random goal at λ = 3/4 and the archived cap
for S+1. Both comparisons check binary64 fields and available per-pair records. Analysis
reuses the registered 6b labels and the pair-decision scoring code for F, signed value
error and success. The plots read `checkpoint-means.csv`, `distance-contrasts.csv` and
`prediction-cells.csv`. On the original plotting stack the PNGs reproduce byte for byte,
and the seven PDFs differ only in their embedded `/CreationDate` timestamps.
