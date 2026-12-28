## Goal

In multi-goal mazes the goal is part of the perception but never changes the effect of a move. An ACS2 rule therefore predicts correctly
without telling goals apart, and its single reward value averages goals that need different moves. One value per goal, r(g), raised test
success on each of 28 mazes for three agents (`per-goal-reward-ablation`). Two questions are open:
- how ACS2 with r(g) stands against a method that shares no value at all, tabular Q-learning with the goal in its state;
- whether the older remedy for the same problem, state values kept outside the rules (Butz and Goldberg 2003), also works with many
  goals, and how it compares with r(g).

On MazeMA r(g) ends at 0.61–0.67. The working explanation is that a rule still averages over cells. Both new methods keep cells apart,
so MazeMA tests it.

This stage adds three agents, runs the whole table grid and a pilot of the state-value agent.

## Definitions (binding)

**Common to the new agents.**
- Input: the whole perception p = (eight neighbouring cells, goal coordinates), exactly what ACS2 receives. Never the agent's own
  coordinates, neither for acting nor in a key.
- ε-greedy training with ε = 0.8 and a uniformly random action; greedy evaluation. Ties go uniformly at random to one of the best
  actions, from the agent's stream in training and from the evaluation stream in evaluation. γ = 0.95.
- Online learning after every environment step. No replay, no GA.
- A step is terminal only when it reaches the goal it is scored for. A truncated episode bootstraps.

**1. `q_learning`.** A table Q(p, a), start 0; an unseen p reads as zeros. After a step (p, a, ρ, p′):
Q(p, a) ← Q(p, a) + α·[ρ + γ·max_b Q(p′, b) − Q(p, a)], without the γ term when the step is terminal.

**2. `q_learning_all_goals`.** The same table and policy, after Kaelbling (1993), section 4.2. Every step makes the update above for every
goal g of the maze's goal set, with g in place of the episode's goal in p and p′, and with reward and termination recomputed for g by
the task's goal function, as relabeling does. A goal that the step's start cell already satisfies is skipped, because an episode for it
would have ended there.

**Learning rate.** α ∈ {0.05, 0.2, 0.5, 0.9} for both variants; 0.05 is ACS2's β and 0.9 is Kaelbling's rate. All four rates run on all
seeds. α* is chosen per variant and aliasing group by the rule under Registration.

**3. `acs_svl`.** ACS2's model with a list of state values: ACS-SVL of Butz and Goldberg (2003), equations 2–6, pages 289–290
of Generalized State Values in an Anticipatory Learning Classifier System, with the goal in the state.
- **Model.** The population learns exactly as in `acs2`: covering, ALP, subsumption, qualities, order, timing, truncation. The rules' r
  and ir are neither updated nor read.
- **List.** One value V(p) per perception that a step has entered, start 0; an absent p reads 0. The key is the whole p, goal included.
- **Predicted perception** of action a in p: among all classifiers that match p and propose a, the one with the highest quality q, with
  no-change classifiers included and ties to the lowest population index. Its effect supplies the attributes it specifies and p supplies
  the rest. An action without a matching classifier has no prediction.
- **Value update,** once per environment step, for the perception p′ just entered with reward ρ, after ALP has learned from that step:
  V(p′) ← V(p′) + β·[ρ + γ·max_b V(predicted(p′, b)) − V(p′)], β = 0.05, with the maximum over actions that have a prediction and 0 when
  none has. A terminal step has no γ term. The perception an episode starts from gets no update, because no step entered it.
- **Greedy action:** the highest V(predicted(p, a)) over actions that have a prediction; with none, a uniformly random action. That V is
  the action's value estimate in the per-pair records. It is on ACS2's scale: 1000 for entering the goal.
- Equation 6 prints no maximum over actions; equations 4 and 9 have it, and so does this agent.
- Departures from the paper, for the README: goal in the state, GA off, ε = 0.8 without the biased exploration, γ = 0.95, truncated
  episodes bootstrap.

**References** from the original archives, never re-run: `acs2`, `acs2_per_goal_reward` (ACS2 r(g)) and
`acs2her_shortened_per_goal_reward` (S+1) on 28 mazes and 20 seeds, the sources `per-goal-reward-ablation` used. Their per-seed primary
and final scores must equal that study's `registered-analysis/seed-scores.csv`.

**Mazes and runs.** As in `per-goal-reward-ablation`: the 28 mazes, aliasing groups, pair protocols, caps L, budgets, checkpoints and
thesis names; training at L; seeds 42–61. Every new run also tests at 100 steps (`--second-test-cap 100`).
- Tables: 2 variants × 4 rates × 28 mazes × 20 seeds = 4,480 runs, all in this stage.
- `acs_svl`: 28 mazes × 20 seeds = 560 runs, of which this stage runs seed 42.
- Per-pair records: all 20 seeds for `acs_svl` and for both table variants at α = 0.05; seeds 42–46 for the other rates.
- Recorded per checkpoint for the new agents, cumulative: value updates, stored and ever-updated values, logical bytes of the value store.
  For the tables the rule fields are zero and knowledge is null.

## Registration

Commit one registration with this whole section before the first run of a new agent on a study maze; unit tests are exempt. The author
has approved the table grid with this card.

- **Comparisons,** paired over 20 seeds, marginal 95% t(19), per maze, primary measure and final point at L:
  1. `q_learning` at 0.05 − ACS2;
  2. ACS2 r(g) − `q_learning` at 0.05;
  3. ACS2 r(g) − `q_learning` at α*;
  4. S+1 − `q_learning_all_goals` at α*;
  5. `acs_svl` − ACS2;
  6. ACS2 r(g) − `acs_svl`.

  Where α* is 0.05, comparison 3 repeats comparison 2 and is reported as such. The ablation gave no `floor` or `too easy` label at L, and
  that carries over. `ceiling` takes a maze out of a final-point verdict when both arms have a mean final success of at least 0.99.
  Verdicts per aliasing group with ⌈n/2⌉, as in the ablation.
- **Choice of α\*,** per variant and aliasing group: the rate with the highest mean over the group's mazes of the primary measure on the
  validation block at L, seeds 42–46. Ties within 1e-12 go to the smaller rate. The test block never enters. Test results of all four
  rates are reported as a sensitivity table, descriptive.
- **Predictions,** judged as supported, contradicted or inconclusive and reported as counts:
  - P1, MazeMA, final point, four parts reported separately: mean test success of `q_learning` at 0.05 and of `acs_svl` is at least 0.95,
    and comparisons 2 and 6 are below zero. Reason: with r(g) a rule still averages over cells; the table and the list do not.
  - P2, without aliasing, comparison 2 in test success per maze, two parts reported separately: above zero at 1k and 3k steps, because a
    rule learns a goal's value from several cells at once and needs fewer visits; below zero at 30k and 100k steps, because by 30k the table
    has updated its entries about three times or more on average in each of the nine mazes, while archived ACS2 r(g) averages 0.57 there.
- **Readings,** fixed now, per group:
  - "the perception and the budget suffice when no value is shared" only if comparison 1 is `improves` in both measures;
  - comparison 2 compares whole agents: "consistent with a cost (a gain) of sharing values over cells" only if it is `worsens`
    (`improves`), in the measure that shows it. A later study with one fixed population makes the causal test;
  - ACS2 r(g) "beats" or "loses to" tuned Q-learning or ACS-SVL, and S+1 "beats" or "loses to" all-goals updating, only if comparison 3,
    6 or 4 is `improves` or `worsens`; for comparison 4 the value updates per step of both arms stand beside it;
  - "state values outside the rules also resolve the conflict between goals" only if comparison 5 is `improves`;
  - a verdict that stands on one maze names the maze; `mixed` is given as counts; `no clear effect` means not shown, never no effect.
- **Views,** descriptive, for every arm and reference that has the fields:
  - time: per group and checkpoint, each comparison in test success as the mean over the group's mazes of the per-seed differences, t(19);
  - first decisions on the test block, per maze, seed and checkpoint. A move is optimal when it shortens the shortest eight-action
    distance by one, as in `trajectory-utility-pair-decisions`. F is the share of pairs whose first move is optimal. A conflict case is one
    start with two different test goals whose sets of optimal first moves are disjoint; every other case of one start and two goals is
    compatible. A case is solved when the first move is optimal in the rollout to each of its goals. Report the solved shares of conflict
    and of compatible cases. References have records on seeds 42–46, so compare arms there, t(4), and give the new arms on 20 seeds too;
  - MazeMA's two cells, (3,2) and (3,6) as row and column in `geometry.json`, which are (2,3) and (6,3) in Łabędzki and Unold (2025): over
    the 11 other goals for which the two cells' optimal sets are disjoint, the share for which both first moves are optimal, all blocks;
  - the 100-step test of the new arms: success and mean steps against the shortest path. The archives of ACS2 and ACS2 r(g) have no such
    test; comparisons at 100 steps are registered with the next card;
  - cost: value updates per environment step, stored and updated values, logical bytes of values and of rules, process CPU and peak
    memory, per maze, beside the references; knowledge and rule count of `acs_svl` beside ACS2 r(g);
  - the counts of intervals above and below zero after Holm's correction over all intervals of comparisons 1–6. A zero-variance
    difference has p = 1 at mean zero and p = 0 otherwise.
- Everything else is post hoc and labelled so.

## Operational choices fixed before measurement

Use the configurations in the adjacent per-goal-reward-ablation plan.json
(SHA-256 7d9606634a9b114922c84c77d9acea358964ebe5e0e3ff27b590b3713684ac66).
Check all three reference prefixes through 30,000 on maze4, mazema and
cassandra4x4_alcs (aliasing), seed 42, before new measurements.
Authorize 250 allocation CPU-hours including attempts and reservations for
these checks, all tables and the seed 42 list pilot. Keep pilot outcomes blinded.

Primary is the arithmetic mean across registered checkpoints within seed.
Use available mazes at each time (only Woods14 at 4M). Count positive and
negative intervals after exclusions. Require at least half in one direction
and none opposite for improves or worsens, both signs for mixed, and at least
one eligible maze to assess a verdict. For P1 use the observed mean for the
absolute threshold. For signed predictions count confidence intervals wholly
on the predicted side as support, wholly opposite as contradiction and the rest
as inconclusive. Give P2 counts by checkpoint and pooled within each part.
Holm uses two-sided paired tests on all primary and final contrasts, including
repeated and ceiling rows. The complete family awaits all six comparisons.
