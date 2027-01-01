# Plain ACS2 beyond the initial tuning range

These [28 runs](plain_limits.json) were added after seeing the pilot and
registered results. They have separate tables and cannot change the pilot
choices, the registered list or C1–C4. Use the existing [musl executable](implementation.json),
pyalcs, GA on and the original evaluation grids. Each row makes all changed
settings explicit. No attribute intervention or quota is enabled. The budget
is 140 CPU-hours within the existing 300, including attempts and reservations.
If needed, omit P2 at u=14 first and then P3. Retain all P1 runs.

| Part | Size and encoding | Change and seeds | Absolute trial cap | Process CPU cap |
|---|---|---|---:|---:|
| P1 | 264 outcome | u=13,14 at ε=.8, seeds 42–43, from each saved D state at 30 M | 300 M | 16 h |
| P2 | 264 flip | ε=1, u=13,14, seeds 42–43 from zero | 300 M | 8 h |
| P3 | 135 flip | ε=1, (u,β)=(14,.05) or (13,.1), seeds 42–46 from zero | 500 M | 2.5 h |
| P4 | 70 flip | ε=1, β=.1, u=8, seeds 42–51 from zero | 100 M | none |

The compact census verified the 264-bit outcome resume from 103,370,000
through 103,390,000 against the original agent. With all switches off, the
study executable reproduced that comparison, normalized SHA-256
`31e43db090720566c56eba17afcf9fc691a964adc65e49ddf68d60ca722c90f7`.
The replay from zero also matched at the starting state. Check the four
compressed source digests, the restored configuration and trial count and
the first new observation at 30,050,000.

## Reading rules

For each P1 and P2 run give W, T99, TK or censoring at the actual trial
reached. W and T99 date the first of three consecutive samples with knowledge
at least .01 and greedy accuracy at least .99 respectively. TK dates the
first knowledge 1. Include the D prefix for P1, preserving streaks across the
join. Show knowledge and E every 10 M, plus the last scheduled observation.
Report any late rise, comparing the last 10 M and the final two 5 M windows
when available. Reaching W demonstrates a start without weights under a
looser u limit in the tested configuration. Otherwise report no start
within the observed horizon. E alone decides nothing.

For P3 and P4 show median TK and T99 alongside the original chosen plain
setting and full on exactly the same pilot seeds. Report each median divided
by the full median, and the change from the original plain choice. Censored
values rank above every event. Give a bound if a median is censored.
If an alternative beats the original setting, state by how much and identify
the registered comparator as suboptimal on those pilot seeds. These are
exploratory comparisons with no new registered seeds.
