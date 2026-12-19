# Greedy success and trajectory-utility share

[plan.json](plan.json) registers the maze protocols, probe, share policies,
comparison grids, references and analysis. The pilot has 140 adaptive runs
(seeds 42–46), 28 scheduled runs (seed 42) and twelve 300k-step identity
prefixes. The three aliasing prefixes are Littman57, Woods101_5 and Woods102.
Both new arms use the archived S+1 full copy update with Random goal.

## Pilot on WCSS

Run from the root of the clean pinned TU clone in `~/acs2-tu`. The driver
derives assignments from the draft and keeps the measurement binary and
evidence under `~/tu_runs/trajectory-utility-greedy-share` on Lustre.

```bash
study=experiments/trajectory-utility-greedy-share
commit=$(/usr/bin/git rev-parse HEAD)
python3 -B "$study/pilot.py" submit "$commit" "$commit"
python3 -B "$study/pilot.py" status
```

Submission holds the build job until the dependency chain has been accepted.
The build uses the MUSL target. Calibration depends on every adaptive and
identity allocation. The identity workers read the original registered
archive paths on WCSS and check the archive SHA-256 and the deterministic
fields, including pair records. Calibration reads the nominal-bin draw
means from registered training rows, weights the five pilot seeds equally,
and writes the one schedule for the scheduled pilot jobs.

Keep the STOP and all receipts from interrupted attempts. After accounting
shows that prior allocations are terminal, `submit --retry-stopped` preserves
those receipts in `prior-attempts/` before starting a fresh attempt within
the original cumulative budget. With `--reuse-binary`, pass the original
measurement commit and the new operations commit. The entry job checks the
saved binary instead of compiling, and recovery requires unchanged measurement
sources. An identity difference stops the protocol for review.

After terminal accounting, generate `cluster-manifest.sha256` in the
study's WCSS output directory from every file, excluding the manifest
itself. Copy the study into the local archive and run from the repository:

```bash
study=experiments/trajectory-utility-greedy-share
archives="$HOME/Desktop/tu-runs"
python3 -B "$study/finalize.py" finish --runs "$archives/trajectory-utility-greedy-share" \
    --archives "$archives" --other-jobs "$other_account_job_count"
```

This checks the two copies and independently repeats archive identity and
schedule calibration. It exports costs, counters, probe and lambda paths and
the forecast under the local archive's `pilot-summary/`. The checkpoint
table includes success on the training block. The probe CPU fraction uses
the full process CPU of its run as the denominator. The final plan pins
the schedule, binary, tables and wave assignments.

## Remaining runs

The 952 remaining runs require a committed CPU-hour approval tied to the
final plan SHA-256. The driver expects a `grid-authorization.json` with
`study`, `final_plan_sha256` and `cpu_hour_limit`, supplied after approval.
Run `python3 -B "$study/grid_driver.py" submit "$commit"` on the clean pinned
WCSS TU clone. The driver validates every job against the registered cells
and uses the retained pilot binary. Each wave is admitted under the
484-job admission limit, including MPX, the wave and its gate. This leaves
16 places within the account's 500-job submission limit. A held wave waits
for capacity without a deadline. The driver records the start and account
job count in `wait-*.json` and emits a notice after twelve hours. The arrays
within a wave have at most 40 concurrent tasks in total. The first wave
depends on a held entry job. Each successor is linked to the preceding
held gate through `afterok` before the driver releases the gate. The driver
records disk and grant readings, command receipts, allocation manifests
and hashes. A study-level STOP blocks worker launch.

### Resume a held first wave after a failed preflight

After the author approves a retry, use `resume_grid.py` when a failed
`sbatch --test-only` interrupted the first wave and its entry gate remains
held. Run from the root of the WCSS TU clone. Keep the clone clean and pinned
to the original worker commit because the accepted jobs check it when they
start. Read the recovery driver from its separately tested and pushed commit
in the same repository. Both commits and the STOP hash go in the recovery
receipt.

```bash
set -o pipefail
study=experiments/trajectory-utility-greedy-share
/usr/bin/git show "$recovery_commit:$study/resume_grid.py" \
    | PYTHONPATH="$PWD/$study" python3 -B - "$worker_commit" "$recovery_commit" "$stop_sha256"
```

The driver checks the live held allocations, accepted manifests, remaining
budget and grant. It preserves the approved STOP and the interrupted
assignment under `grid/resumes/<stop_sha256>/`, then submits the missing
arrays in the registered chain. The first wave counts its accepted jobs once
toward both account capacity and CPU. The normal worker and `status` commands
continue to use the original worker commit. A new failure records a new STOP
and requires another author decision.

### Restart after the stopped chain is terminal

After the author approves a retry, load the pinned recovery commit in the
clean WCSS TU clone. Confirm that there are no live grid jobs and calculate
the active STOP record's SHA-256. Run from the repository root:

```bash
python3 -B "$study/restart_grid.py" "$commit" "$stop_sha256"
python3 -B "$study/grid_driver.py" status "$commit"
```

The restart verifies every saved completion and its registered cell. It
keeps the already completed waves and accepts a terminal restart only when
the remaining waves have no successful cells. It moves the stopped suffix,
including partial rows and terminal CPU charges, under
`grid/restarts/<stop_sha256>/`. A fresh held entry begins the first missing
wave. The remaining waves, arrays, limits and pilot measurement binary come
from the original registration. Each replacement checks the intact rows of
any earlier prefix bit for bit, excluding host and measured time. The
cumulative budget includes the active grid, preserved attempts and pilot.

## Verify the completed grid and reproduce the registered output

When `grid_driver.py status` reports `complete`, generate the manifest on
Lustre after the final command that writes accounting or receipts:

```bash
cd "$HOME/tu_runs/trajectory-utility-greedy-share/grid"
LC_ALL=C find . -type f ! -name cluster-manifest.sha256 -print0 \
    | LC_ALL=C sort -z | xargs -0 sha256sum > cluster-manifest.sha256
```

Copy that directory, including restart evidence, to the `grid/` subdirectory
of the local pilot archive and verify the checksum and inventory. Keep the
original reference archives as siblings of the study directory. From the
repository root run:

```bash
study=experiments/trajectory-utility-greedy-share
archives="$HOME/Desktop/tu-runs"
runs="$archives/trajectory-utility-greedy-share"
python3 -B "$study/registered_results.py" --runs "$runs" --archives "$archives" \
    --output "$runs/registered-analysis"
python3 -B "$study/check_registered_outputs.py" --runs "$runs" --archives "$archives" \
    --analysis "$runs/registered-analysis"
python3 -B "$study/registered_figures.py" --analysis "$runs/registered-analysis" \
    --output "$runs/figures"
```

The analysis audits the accepted dependencies, cell coverage, complete
files, pilot archive identity and any recovered prefixes. It keys every
score by clock, maze, seed, arm and checkpoint. The primary and 100-step
comparisons use the total clock. Contrast 3 uses the same eligibility on
both clocks. The distance view pools pair counts within seed in the
registered distance bins. The probe view uses the timestamp in each row
and records its basis. `wall_seconds_total` is the elapsed-time proxy for
the single-threaded checkpoint process when the row lacks process CPU. The
whole-run probe cost uses process CPU. The output checker recomputes paired
intervals and regenerates all registered CSV and JSON files. Figures use
Matplotlib. Reference containers may require `zstd`.

```bash
cargo test --workspace --release
cargo build --release --bin acs2-measure
python3 -B -m unittest discover -s experiments/trajectory-utility-greedy-share
```
