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
