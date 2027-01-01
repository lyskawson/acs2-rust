# Matched plain ACS2 runs at 264 bits

The [20 additional runs](paired_plain.json) were designed after observing
the [earlier extension](plain_limits.md). Seeds 100–109 are new to plain
ACS2 at this size. They match the registered full and choice runs. This
comparison changes neither the original list, the pilot selections nor
C1–C4. The study budget is now 740 CPU-hours, including up to 500 for
these runs, counting every attempt and outstanding reservation.

Run from zero with the unchanged [musl binary](implementation.json),
default study settings, no interventions, u_max 13, β=.05, every 50,000
trials. Stop at sampled TK, 3,000 M trials or the process CPU limit.
Allow 50 additional minutes per allocation for scheduling overhead and
archiving. Each row has its own single-core allocation.

| Encoding | ε | Seeds | Process hours | Allocation minutes |
|---|---:|---|---:|---:|
| outcome | .8 | 100–109 | 28 | 1730 |
| flip | 1 | 100–109 | 20 | 1250 |

At 135, u_max 13 won in flip and came within 4% of the outcome winner.
At 264 in outcome, 13 and 14 gave similar start times where observed,
but 14 allowed only about a third to half as many trials per hour.
In flip ε=1 won at 70 and 135. In outcome ε=1 had not been tried at 135
or 264 and .8 had produced starts. There was no separate tuning procedure
at 264. Earlier observations at 264 informed the design.

## Reading rules

Use the original sample and event definitions. W and T99 date the first
point in three successive readings with knowledge at least .01 and greedy
accuracy at least .99 respectively. TK dates the first knowledge of 1.
For each run give events or actual trials reached, and knowledge, accuracy,
E and rule count every 50 M and at the last observation. Distinguish that
observation from the stop trial. Without W report no start within the run's
horizon. List isolated positive knowledge readings that disappear, without
counting them as starts. Report increases in knowledge, accuracy and E from
10 M before the last observation to that observation. No endpoint is a ceiling.

For each encoding and arm show counts out of ten and medians for all three
events. Substitute actual stop trials for missing events, sort and average
positions five and six. Label this a lower bound if either position is
censored or an event there comes after any censoring. Handle ties at a
censoring point conservatively. This convention applies only to this
matched comparison. Show ratios of medians on these same ten seeds in
both directions. Plain divided by an observed weighted median gives a
speed factor or its lower bound. The reverse ratio then has an upper
bound. If both are lower bounds their quotient cannot establish a factor.

The expectations are descriptive. Count outcome starts by 100 M against
the expectation of at least seven. Compare flip W with about 360 M,
extrapolated from the 27-fold change between 70 and 135 bits.
