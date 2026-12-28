# Multiplexer rule census

The manifest expands registration.json in group, encoding and seed order. Inputs occupy
positions 0..k (exclusive), most significant address bit first. Validation occupies
position k. Each run starts both ChaCha streams at its seed. Training uses the reach
protocol with the stated overrides. No treatment arms. Flip and outcome have separate
tables. Only flip is comparable with conventional MPX. The endpoint is the first
perfect knowledge sample on the registered grid, with right censoring at the trial
limit where present. Accuracy uses the same fixed 50,000 inputs at each evaluation
and a private freshly seeded tie breaker. T99 dates the first point in a run of three
accuracies at least .99. Missing events stay missing.

Measure the whole population on the evaluation grid, additionally every 30,000 through
1.02 M at 70, and at whole saves and the end. Include every such point for E. Take-off
dates the first of three consecutive E values at least 1.5, 2 (primary) or 3. E divides
total address specificity by total input specificity times a/k. Count each macro once.
True accuracy averages, over compatible addresses, 1 for agreement with the rule's
claimed answer, 0 for contradiction, and 1/2 for unknown addressed data. For proper
coverage, require identical action and effect and a strict literal subset including
validation. Count each covered rule once per tier (any, exp>20, also unmarked, also q>.9).
Save compressed populations at the registered trials reached by save seeds and at TK
or censoring. Keep all final checkpoints.

Report timing per seed for E, the first maximum population observed after a trial,
50 simultaneously reliable rules, accuracy >.55 and first positive sampled knowledge.
Separately trace the first 50 distinct macro IDs ever reliable, ordered by crossing
within a trial. Keep both crossed parents, absorption targets and in-place changes.
Siblings share at least one direct parent. Count deaths of inserted macros through the
last trial, distinguishing absorbed proposals, deletions of micro copies and censoring.
Compare order by within-group concordant, discordant and tied seed pairs with both
times observed. Summarize turnover by trial intervals ending before T(2), from T(2)
to T99, and thereafter, retaining event order if T99 comes first. The interval ending
at an event belongs to the preceding period. Report the first three-point stretch
with Pearson r >= .2 as a descriptive reference together with raw r and band counts.
No significance test or decision on a later stopping rule.

## Reproduction

Build the pinned clone with `cargo build --locked --release --target x86_64-unknown-linux-musl --bin mpx_census`.
Run `python3 -B experiments/multiplexer-rule-census/batch.py submit ROOT` only for an
authorized first submission with a fresh result root. The code checks the full initial
reservation, shared queue and grant and uses the grid command builder. The checks
bracket the arrays. The first reads both reference snapshots under ROOT/../../mpx_snapshots.
The second reads the 1.5 M checkpoint of the 135-bit seed 42. A failed real task
records STOP, invalid dependencies leave the queue. Never repeat the first submission
to recover work. Reconcile all allocated and reserved seconds first.

The binary takes a single JSON argument as in the task's allocation.json or options.json.
Use `mode=inspect` with k, seed, encoding, input, grid and u for a read-only sealed
checkpoint, or `mode=resume` with an absolute max_trials for the comparison. Resume
is restricted to unfinished MPX learning checks with no evaluation debt. It never
publishes origin-dependent statistics. Checkpoints lack lineage and the initial
experience of each resident. Run in an empty output directory. Original full-state
serialization is applied in batches of 256 with a whole-stream checksum. The binary
rejects inputs outside the MPX alphabet and relies on its constant initial validation.
A condition uses two masks (specified and one) and a mark one per symbol. Position k
represents the fixed validation symbol separately from input statistics. Physical
slots are reused. The matching index rejects conflicts by literal, and the survivors
are sorted by monotonically increasing proposal ID. All evaluation uses separate RNGs.

## Output dictionary

Each census.jsonl line has absolute trial, exact post-trial peak so far and first time
of 50 simultaneously reliable rules. Knowledge and accuracy are null off their grid.
Histograms are indexed by count, by floor(100 x) for probability, and by experience
bands 0, 1, 2, 3–5, 6–20, 21–100, 101+. Stats put the whole population before the
bands and preserve null correlations. Each turnover array covers (previous trial, trial].
The last death histogram bin is 100 or more. Applications retain the uncapped sum.
An inserted macro can die in its birth trial. Micro decrements are recorded separately.

Both zstd streams store unsigned base-128 little-endian varints. Each turnover trial
starts with cover, expected, unexpected, genetic proposals, subsumed, identical,
quality death, deletion death, micro decrement, empty and duplicate GA proposals.
For each macro death read 2 × applications plus 1 for action-set deletion, 0 for quality.
To recover insertions subtract absorptions and the two GA filters from proposals.
Every lineage event starts with tag, trial, ID. Tags 0–3 are proposals with first
parent, second parent (0 for absent), address before copying, after mutation, and at
birth. Address state stores the specified mask in the low byte, values in the high
byte, bit 0 for the first address input. Tags 4–5 carry the recipient ID, 6–7
applications at death, 9–10 zero or the duplicate target, 11 old and new address on
parent generalization, 12 address at first reliability for the first 50, 13 insertion
without a payload. An identical GA target can be marked and gain no numerosity.
An absorption links to a recipient, without changing its structural parents. Genetic
births record a second parent only when crossed. Report changes relative to the copied
parent, splitting mutation and crossover. Lifetimes of survivors are lower bounds.

Compile history.rs with rustc --edition 2021 -O. For each lineage run pipe its output
with the compressed history as the sole argument into ROOT/../families/RUN.csv. The
first pass identifies the complete structural ancestry. The next checks every event
and retains family, sibling and incoming absorption records. Then run
`python3 -B experiments/multiplexer-rule-census/analyze.py ROOT TABLE_DIRECTORY`.
Run history.rs tests with rustc --edition 2021 --test. The Python suite is discoverable
by unittest. Rebuilds of the packed engine should repeat the old-agent differential
tests, full sealed comparisons, and archive checks.

History also accepts a turnover.zst path and a comma-separated grid. In that mode
it checks both death counts on every trial and emits independent interval counts
and sums of applications. audit.py runs both checks, verifies the input digests
and extracts the families in one array task per registered pack.

## Forecast assumptions

forecast.py takes TABLE_DIRECTORY and ROOT. It applies separate reference distributions
to each size and encoding. The per-run time scenario uses the largest measured elapsed
cost in the stratum, including observations and saves. The memory scenario starts at
maximum measured RSS. Hold population fixed for unmeasured settings except when raising
the action-set threshold or specificity cap. For capacity planning allow twice the
population at twice theta_as and twice per additional unit of u_max. Scale time and
memory linearly with that factor. These are explicit stress assumptions, with no
measured response of the population or stopping time to a change. At 264 extrapolate
the 20,000-trial compact training rate at the observed population to 20 M trials.
The 264 reference peak column denotes the starting count. This extrapolation excludes
additional census and evaluation costs. Confirm T(2) at the third point before stopping,
then date it back to the first. No treatment was run.
