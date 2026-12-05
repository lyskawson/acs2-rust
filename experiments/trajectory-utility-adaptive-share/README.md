# Adaptive and scheduled shares for trajectory utility

The study compares an adaptive Random goal share with a calibrated schedule and
archived fixed-share and S+1 references on 28 mazes, seeds 42–61, at both
registered test caps. [Results and definitions](../../docs/ARCHITECTURE.md#adaptive-and-scheduled-shares-for-trajectory-utility)

## Registration and pilot

- [plan.json](plan.json) registers the two new arms, routes, counters and
  contrasts. [pilot.py](pilot.py) records the pilot protocol. The 168 full
  pilot runs enter the grid. The pilot also includes twelve identity runs at a
  fixed share. [finalize.py](finalize.py) used the pilot to calibrate the draw-weighted
  [schedule.json](schedule.json) and estimate the run limits.
- [final-plan.json](final-plan.json) pins the calibrated schedule, the pilot,
  inputs and binary. [grid-waves.json](grid-waves.json) gives the original
  plan and [grid-authorization.json](grid-authorization.json) pins the original
  execution inputs. The completed grid kept the WCSS binary from `9c5f8df`
  with SHA-256 `77aa9d0a093172e73e3ecd077dab2d926f6d91b32b1662bd4308dc409a3c3ffd`.

## STOP and held-gate restart

On December 2 the old grid stopped on `errno 122` during a write to the
home filesystem. The contemporaneous readings leave both the account
quota and the shared volume as possible causes. The move of `~/tu_runs`
to the project Lustre area used `rsync -aH` followed by SHA-256 comparison.
The home symlink preserves paths and the worker's logs, output and temporary
files resolve onto Lustre. The stopped grid retained 145 complete runs.
Its other 93 first-wave runs were rerun from scratch. The 238 jobs in the
original second wave and 476 planned for the last two waves had yet to run.

The authorized restart used `restart-operations/restart.py` from the archive and
the `restart-authorization.json` stored alongside it. The historical submission
commit was `7aadc83`. Through [restart_grid.py](restart_grid.py), the committed
port reuses [grid_run.py](grid_run.py) for the allocation and worker guards and
[waves.py](waves.py) for admission. It takes the run, output, storage, clone
and work paths, the disk project and mount, and the submitter and grant as
arguments. Live workers inherit those values via `TU_RESTART_*` environment
variables. Use the existing historical receipts for offline verification.
Any future submission would require its own authorization, a clean pinned
checkout containing the driver, and matching receipts for that driver.

| Wave | Runs | Accepted predecessor | Held successor gate | First measured start (CET) |
|---|---:|---|---|---|
| 1 | 93 | — | 6490346 | Dec 2 22:06:50 |
| 2 | 238 | 6490346 | 6490427 | Dec 3 03:23:53 |
| 3 | 238 | 6490427 | 6501910 | Dec 4 13:56:26 |
| 4 | 238 | 6501910 | — | Dec 4 19:59:55 |

An accepted successor array records the predecessor's `afterok` link.
Each intermediate gate is submitted held and released after all of the next
wave's links exist. A released or lost gate prevents admission. A submission
that would exceed 500 account positions waits, counting MPX and all partitions.
The total array throttle is at most 40. The driver checks spent CPU, outstanding
reservations and all new limits against 1,500 CPU-hours, runs the bound grant
check and `sbatch --test-only`, and applies the saved STOP and allocation guards.
The disk commands record observations for manual interpretation. Partition
visibility and eligibility were also checked manually before submission.

The December 3 test for wave 3 returned `Invalid partition name specified`.
The scheduler stopped before accepting the wave, leaving gate 6490427 held.
WCSS restored partition access December 4. The authorized resubmission preserved
the old STOP, manifest and disk snapshot and admitted waves 3 and 4. The December
24 test-only prediction was a scheduler estimate. The last measurement ended
December 5 at 01:49:12.

The accounting is deduplicated by allocated `JobIDRaw` across the pilot attempts,
the stopped grid and the restart. The total is 1,923,002 CPU-seconds (534.167222
CPU-hours), including 292,250 for the pilots, 67,573 for the stopped grid and
1,563,179 for the restart, with zero reservations left. The archived restart had
810 successful allocations, including three gates. Its 93 prefix checks cover
203 complete pre-STOP rows with their pair records. Host and timing fields are
excluded from the binary64 identity check.

Disk snapshots are under `stage2-restart/waves/`. They include `quota -s`,
`df -h` and the Lustre project quota. For waves 3 and 4, home usage was 2,744 MiB
and the project used about 9.6 million KiB with a hard limit of 209,715,200 KiB.
The Lustre and local copies were verified with SHA-256, with 7,563 files in the
completed restart copy. The ledgers, failed attempts, raw rows, proofs, original analysis and
`RAPORT-ETAP2.md` are in the study archive.

## Offline reproduction

From the checkout root, set `ARCHIVES` to the directory containing the study's
original local copy and its sibling reference archives. Set `OUT` to a new
directory outside the checkout and all input directories. The scripts need
Python, `zstd` for packed references and Matplotlib for figures.

```bash
CODE=experiments/trajectory-utility-adaptive-share
RUNS="$ARCHIVES/trajectory-utility-adaptive-share"
python3 -B "$CODE/restart_grid.py" --runs "$RUNS" verify
python3 -B "$CODE/registered_results.py" --runs "$RUNS" --archives "$ARCHIVES" --output "$OUT"
python3 -B "$CODE/check_registered_outputs.py" --analysis "$OUT" --output "$OUT"
python3 -B "$CODE/registered_figures.py" --analysis "$OUT" --archives "$ARCHIVES" --output "$OUT/figures"
python3 -B -m unittest discover -s "$CODE" -p 'test_*.py'
diff -rq "$RUNS/registered-analysis" "$OUT"
```

This procedure replays the identity check before any scientific calculation,
then exports the registered contrasts, views, predictions, counters,
validation choice, costs and figures. It uses no cluster commands and writes
only under `OUT`. The cost table keeps the recorded reference provenance
paths. On the original local copy those and the measured paths match the
archived CSV. A relocated measured archive supplies its new local path.
With Matplotlib 3.10.8 and the original fonts, the tables and PNGs reproduce
byte for byte. The PDFs embed a new creation timestamp. For a strict comparison
of the PDFs, normalize the `/CreationDate` metadata and compare the resulting
bytes. The figure-data check also compares the plotted coordinates for every
line and the vertices of each band.
