# Multiplexer attribute weights

The registration and the deterministic expansion in `protocol.py` precede data
collection. Exploratory results on seeds 901–904 at 37 through 521 were known
when the thresholds were set. No tuning uses seeds 100–129.

## Measurement

Use the same 50,000 inputs at each observation. Stop at sampled TK, the trial
limit, or the specified large-size process CPU limit checked every 500 trials
and after observations. T99 and W date the first of three consecutive samples
with accuracy ≥ .99 and knowledge ≥ .01 respectively. The rank clock uses
three consecutive refreshes, resolving equal scores by lower position. Use
the scores actually supplied to the learner. E is descriptive only.
The quota applies to marked ALP proposals, including the unexpected case.
Only own errors count. Copies and covers start at zero. The permutation uses
ChaCha stream 1 at the run seed. Weighted and quota outputs are read-only
population archives. After decompressing, the first line identifies the
archive, followed by the sealed canonical rendering for comparison.

At the requested initial grids, extrapolating fixed-sample costs from the
previous census through about 5 M trials gives median measurement/learning
ratios .57 at 70 and .36 at 135 (times six for the new frequencies).
Use every fifth interval after 5 M across both sizes, anchored at 5 M.
The continued 264 run retains its 5,000-trial clock. Its endpoints and learning
CPU are prospective from 103,370,000, with absolute trial labels.

## Pilot and selection

Expand 1,026 pilot runs. B tests four offsets from address width, using seeds
42–51 except 42–46 at 264. C and E resolve the B choice on the node after B.
D runs independently. A uses defaults once in each applicable cell. At 135
flip it uses epsilon one and seeds 42–46. For each size and encoding use
the lowest median TK if any setting has at least half the TK events, otherwise
the lowest median T99. Censoring ranks above every event, including for even
medians with a censored upper middle. Resolve ties by default, then smaller
u, then arm name. Stop if both 135 B winners have fewer than half TK events.

Freeze the selections, implementation and expanded list before submitting
the registered jobs. C4 compares the shuffled pilot to the same seeds from
the selected B arm. For ratios involving a censored median report bounds
using the actual observation limits. A ratio with an unestablished inequality
cannot establish success. Only flip bears on conventional MPX.

## Execution

Run `python3 -B experiments/multiplexer-attribute-weights/grid.py submit ROOT pilot`
on the pinned musl checkout, with a new study subdirectory ROOT. The registry,
source commit and binary digest bind each allocation. Keep all raw outputs
outside version control. The budget counts allocation CPU seconds and full
time limits for outstanding jobs. A failed task writes STOP.

Run `analysis.py RAW TABLES freeze` only with complete A, B, C and E.
D is independent and can continue. Commit the generated choices, implementation
and list of runs. The registered driver recomputes the A/B choices from the
pilot, checks the executable against the pilot hash and regenerates the list.
The registered grid uses the same submission command with `registered` in
place of `pilot` and a separate ROOT in the same RAW directory. The 30 C2
runs form their own array. Both larger sizes depend on its success and check
the count of TK events before invoking the learner. Run
`analysis.py RAW TABLES report` once D and all authorised comparisons have
finished. Report paired ratios as arm divided by tuned plain. A missing ratio
can have a one-sided bound. The range columns give observed events only.

## Incomplete continuation and additional seeds

The continued run exhausted its allocation before the next population save.
Only a matching TIMEOUT in `RAW/accounting.psv` enables the panel fallback.
Its trial, rule count, E and CPU fields refer to the last complete scheduled
observation. The exact peak, final population archive and reliability counts
are unavailable. No other arm admits this fallback.

After the five large-size results were known, seeds 105–109 were added at
both sizes with the identical executable and arguments apart from the seed.
They live under `RAW/extra` and retain the original command's part tag.
The report validates their manifest against the frozen seeds shifted by five
and writes separate `additional_runs.csv` and `additional_arms.csv` files.
They enter neither selection nor the four criteria.
