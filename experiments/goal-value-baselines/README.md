# Goal-conditioned value baselines

The immutable [registration](registration.md) uses the ablation configurations, names,
perceptions, actions and distances. All new arms train on the registered pair distribution
at L and evaluate at L and 100. Only the eight sensors and desired coordinate tokens enter
a value key. The achieved coordinate is used by the task objective and the all-goals skip.

The table rate is `agent_parameters.alpha`, supplied by `--alpha`. The shared
`preset.beta` stays 0.05 on every row. The all-goals table uses Kaelbling (1993),
section 4.2, skipping goals satisfied before the move. Rows are indexed by the sensor
vector and then the sorted finite goal index. A new sensor vector allocates eight
values and one update mask for each goal. Reads during evaluation allocate nothing.

ACS-SVL follows Butz and Goldberg (2003), equations 2–6. As in equations 4 and 9,
use the maximum over predicted actions in equation 6. The highest-quality matching
classifier predicts each action, including no change. Population order resolves
equal qualities. Store values on entry after ALP, with no reward learning on rules.
The ALP routine retains the unused structural r and ir fields when cloning rules.
The goal is part of the state, GA is off, exploration is unbiased with epsilon 0.8,
gamma is 0.95 and truncation bootstraps. The action estimate for an unmatched
population is zero. A greedy match uses the value of the predicted perception.

## Original execution

The commands through the continuation below document the completed allocations
at f02b8fb and 3a4db6f. Use the approved replication and complete analysis
sections for later work. The original 250-hour ceiling was replaced by the
cumulative 120-hour limit. Do not resubmit completed measurements.

Run the repository gates on a clean revision and use the same detached revision in
the TU clone. The Python drivers use the standard library, the grid helpers and
the existing Slurm, accounting, build and resource collection routines. Cluster
commands run from the root of the pinned clone. Use a fresh results directory
for the initial submission. The pilot command creates it.

```sh
study=experiments/goal-value-baselines
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$study/dispatch.py" pilot "$revision"
python3 -B "$study/dispatch.py" status "$revision"
```

The held build precedes nine seed 42 identity prefixes, followed by two arrays
for 28 list pilots and 28 packs of eight table scouts. They require a successful
identity gate. Prefixes use the original options without the second cap.
Validate archive and current commits separately. Compare shared keys recursively
in binary64 including per-pair data. Exclude source state, commit, host, CPU model,
wall clocks and CPU times. Record one-sided keys. Any other difference stops execution.

Once all scouts finish, use the same revision for the remaining tables.

```sh
python3 -B "$study/dispatch.py" grid "$revision"
python3 -B "$study/dispatch.py" status "$revision"
```

One array distributes the remaining 4,256 runs over 152 tasks by decreasing
observed scout cost. Add 0.5 s per process and give the heaviest pack a factor
of 1.80 plus 120 seconds, rounded up to minutes. Check cumulative reservations
against the 250 CPU-hour limit. A STOP or failed allocation requires investigation.

Once every measurement is complete, submit analysis, check completion, then pack.
Status is an immediate query. Run these commands separately at each gate.

```sh
python3 -B "$study/dispatch.py" analysis "$revision"
python3 -B "$study/dispatch.py" status "$revision"
python3 -B "$study/dispatch.py" pack "$revision"
python3 -B "$study/dispatch.py" status "$revision"
sha256sum ~/tu_runs/goal-value-baselines/delivery/sha256.json
```

The analysis job runs the table generator twice and compares every file digest.
To regenerate independently on a compute node with the same Python version,
use `python3 -B experiments/goal-value-baselines/analysis.py NEW_DIRECTORY`
after measurement accounting. The original source paths, archive index, cost
tables, diagnostic inventory and reference score file are checked. The six old
ACS2 runs per seed have compact scores in the original grid. Enrich only the
first-action view from the separate per-pair diagnostics after checking shared
fields. Validate all 1,680 archived primary and final scores before writing results.

Transfer the delivery directory as files. Check the manifest hash from Lustre and
run `python3 -B experiments/goal-value-baselines/delivery.py DELIVERY SHA256 NEW_DIRECTORY`
on the receiving machine. Only tables, identity receipts and accounting are copied
out. The validator streams all regular members, checks the exact set and individual
digests, and rejects duplicate or unsafe paths. The subsequent final accounting
includes the packing job itself and is transferred separately.

## Tables

`rates.csv` uses only validation checkpoint means from seeds 42–46. The signed
contrasts in `comparisons.csv` and `paired.csv` use the test block. The repeated
contrast flag, ceiling exclusions, supporting maze names and counts accompany
the group verdicts. The sensitivity table reports every rate. Raw two-sided
p-values use Student's t with 19 degrees of freedom. Holm counts require the
complete family of 336 intervals and appear only in the complete analysis.

Decision rates use all test rollouts, including random fallbacks, and unordered
pairs of goals at each start. The MazeMA two-cell measure uses all blocks. Missing
case denominators give blank shares. Comparisons use five shared seeds. Additional
twenty-seed estimates are available for both tables at 0.05. Cap 100 averages
include failures at the cap and the ratio is the mean length divided by mean
shortest distance.

`stores.csv` gives cumulative update counts and current occupancy at each checkpoint.
Logical bytes count sensor/index and goal keys, f64 values and update masks for
tables, and full keys and f64 values for the list. Exclude allocator overhead.
Rule bytes are the classifier size times population length. The archived per-goal
store is the residual of population bytes after subtracting rule bytes. Plain ACS2
holds r and ir inside its classifier, so its reported value bytes overlap rule
bytes. One reward pair counts as one prediction entry. Leave unrecorded update
counts empty. Peak RSS is in KiB. Pilot rows report cost and model fields only.
The forecast scales seed 42 allocation by the corresponding archived ACS2 r(g)
seed ratio. Limits use the higher of pilot time and the scaled per-maze maximum,
times 1.80 plus 120 seconds, rounded up to minutes. Forecast generation does not submit jobs.

## Continuation after an expired scheduler dependency

The initial operations and measurement revision is f02b8fb. Three unsuccessful
test-only submissions for the packed grid referenced jobs past the scheduler's
retention period. No grid allocation was created. The shared stop interrupted
the list pilot on MazeE1, MazeE2 and MazeE3. Preserve the original STOP, the
17 checkpoint rows and the accounting for all 66 allocations.

The authorized continuation uses `dispatch.py resume REVISION` once from the
clean operations revision. It checks the original terminal allocations against
sacct, retains the original musl binary, verifies that the grid assignment is
unchanged and submits exactly the three interrupted runs and one packed grid.
Check the prefixes through all saved checkpoints, excluding only time and
provenance as in the identity check, and require identical key sets. The
continuation has its own STOP and submission records. Completed prerequisites
are verified against accounting before submission. Only jobs submitted together
use SLURM dependencies. Do not run the separate grid command after resume.
Use the status, analysis and pack commands with the continuation revision.
Accounting under continuation includes the initial 2,602 CPU-seconds.

## Pending list plan

`python3 -B experiments/goal-value-baselines/plan.py TABLES/forecast.csv` checks
the registered plan byte for byte. It contains the remaining 532 list runs only.
Use one seed per task for limits above ten minutes, otherwise up to four successive
seeds per task in the same maze. The pack limit sums the individual limits.
Group equal limits into arrays in a single submission, retaining a ceiling of
182 tasks and the account admission bound. Measurement uses the retained binary.
The plan carries no CPU-hour authorization and has no submission entry point.

## Precision and stops

Use absolute tolerance 1e-12 for the inclusive final ceiling and P1 threshold
and for ties between validation means. Treat a constant difference with
absolute mean at most this tolerance as zero throughout, including Holm.
Retain uncertainty for nonconstant differences however small their mean.

A submission failure writes SUBMIT-STOP.json. Both it and STOP.json prevent
any new submission or start in a pack. Only STOP.json interrupts an active
measurement. A worker that encounters the submission stop between runs
does not promote it to a measurement stop. Node, measurement and write
failures in a worker still write STOP.json. No automatic retries of failed jobs.

## Approved list replication

The authorization supersedes the pending status without editing the registered
plan. The cumulative limit is 120 allocation CPU-hours, including the original
10,961 CPU-seconds and all reservations. Use the existing binary in the study
build directory. The pinned digest is in plan.json. Never rebuild it for this
grid. Keep the clean clone pinned until its last worker exits.

Run each step from the TU clone on WCSS. The commands below are separate
foreground invocations. After each submission, inspect status until every
allocation is complete. A failed allocation, timeout or either stop file
requires investigation and explicit authorization before a retry.

```sh
study=experiments/goal-value-baselines
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$study/dispatch.py" stage2 verify "$revision"
python3 -B "$study/dispatch.py" stage2 status "$revision"
python3 -B "$study/dispatch.py" stage2 grid "$revision"
python3 -B "$study/dispatch.py" stage2 status "$revision"
python3 -B "$study/dispatch.py" stage2 archive "$revision"
python3 -B "$study/dispatch.py" stage2 status "$revision"
```

The verify worker regenerates all twenty original CSVs against the archived
manifest, including the forecast used to reconstruct the plan. The grid
command groups the exact 182 packs into twelve arrays by wall limit, longest
first. Every submission checks its own grant, cumulative bound, manifest,
account occupancy and scheduler admission. No dependencies cross submissions.
Job records in stage2/submissions and their sacct states gate each action.
The archive worker seals stage2 on Lustre. Transfer stage2/delivery and use
delivery.py with the manifest digest as above. The original delivery,
historical stop and final ledger remain immutable.

## Complete registered analysis

After the verified delivery of the list grid, pin the results revision that
records its manifest digest. From that clean clone run the results command
once. Check the allocation state before collecting the final receipt.

```sh
study=experiments/goal-value-baselines
revision=$(/usr/bin/git -C "$PWD" rev-parse HEAD)
python3 -B "$study/dispatch.py" stage2 results "$revision"
python3 -B "$study/dispatch.py" stage2 status "$revision"
```

The results worker uses one CPU and 16 GiB for two full passes. It reads the 28 original list runs, including the three
completed continuations, plus the 532 runs checked against the sealed grid.
It regenerates the source scores for the tables and the three reference
agents. It preserves the original rows for comparisons 1–4, first decisions,
time, costs and predictions. The single-seed list cost in costs.csv is replaced
by the full mean. The pilot and forecast files still refer to seed 42.

The worker compares two complete output trees by relative path and SHA-256
before sealing stage2/report/delivery. Transfer and verify this delivery into
a fresh output directory with delivery.py. For another independent byte
check on a compute node use the same Python environment and run

```sh
python3 -B experiments/goal-value-baselines/results.py NEW_DIRECTORY
```

The command validates inputs and compares the new directory to the original
stage2/report/tables. The complete comparison CSV contains all 336 marginal
intervals. holm.csv counts two-sided step-down rejections on that entire
family, including ceilings and repeats. zero-variance.csv keeps both the raw
mean and the decision mean. P1 uses four separate judgments.

The requested descriptive plots in figures/index.html use the test block
at L and the 20-seed means in curves.csv. Each maze has a standalone SVG.
The top chart uses 0.05 for both tables. Separate panels show every rate
for each table and mark the validation choice. Steps are logarithmic.
Hovering a plotted series highlights overlaps. The seed-curves.csv source
also includes the shortened hindsight reference.
