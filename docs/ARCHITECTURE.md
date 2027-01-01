# Rust workspace architecture decisions

Decisions that are not recoverable from reading the (P2-scaffold) signatures and
that P3–P8 depend on. PROJECT_CONTEXT.md remains the curated source of truth;
this file records implementation-level choices made while executing the build
plan.

## Crate layout and dependency direction

```
acs2-bench      ──▶ acs2-agents, acs2-core, acs2-envs
acs2-measure    ──▶ acs2-agents, acs2-core, acs2-envs, acs2-trajectory
acs2-agents     ──▶ acs2-core, acs2-trajectory
acs2-trajectory ──▶ acs2-core
acs2-envs       ──▶ acs2-core
acs2-core      ──▶ (no workspace deps; rand/rand_chacha and sha2)
```

`acs2-core` depends on neither `acs2-envs` nor `acs2-bench` (P2 gate). Verified
with `cargo tree -p acs2-core`.

## The Environment port lives in `acs2-core`, not `acs2-envs`

The **trait** (`Environment<N>`, `StepOutcome<N>`) is defined in
`acs2-core::ports::environment`. This is forced, not a preference:

- The shared `LearningAgent` contract and exploitation trial live in `acs2-core::trial`;
  the learning agents implementing that contract live in `acs2-agents`.
- The loop calls `env.reset()` / `env.step()`, so it must name the `Environment`
  trait.
- The P2 gate forbids `acs2-core` depending on `acs2-envs`.

Therefore the port must live in core (Dependency Inversion: the domain defines
the interface; the outer layer implements it). `acs2-envs::maze::Maze`
implements `acs2_core::ports::environment::Environment<8>`. A generic `reset`/`step`
over `Perception<N>` carries no maze specifics, so core keeps "zero environment
knowledge". This mirrors how RNG is already injected via a core trait (§8).

## `ClassifierRef` is a positional index — deletion contract

Match sets and action sets are `Vec<ClassifierRef>` where
`ClassifierRef = usize` indexes into `Population`'s internal `Vec<Classifier<N>>`
(`acs2-core/src/representation/population.rs`). This deliberately avoids pyalcs's shared-mutable aliasing of
the same classifier objects across population/match-set/action-set.

Consequence that must be honored in P4/P5: a positional index is invalidated by
any mid-`Vec` removal (every later index shifts). **Append never shifts; only
deletion does.** ALP deletion (incorrectly-anticipating ∧ inadequate, SPEC D.6)
*does* fire within the 500 explore episodes, so:

- `apply_alp` is the **sole owner** of population mutation and set consistency.
- Deletion is **deferred to after** the per-item ALP loop (collect victims,
  delete once), never interleaved with iteration over the action set.
- After `apply_alp` returns, the agent **re-derives the match set** before
  selecting an action (match is a pure function of state + population, so this is
  equivalent to pyalcs's "extend match_set with new matchers" and also absorbs
  any deletions). This is the chosen resolution ("option b": plain `Vec` +
  re-scan) over a tombstoning/slotmap store.

A naive `Vec::remove` mid-loop reintroduces an index-aliasing bug that surfaces
only as a P8 differential mismatch, not a compile error — hence this note.

### P8 discovery: pyalcs `apply_alp` mid-iteration skip (a fourth pyalcs hazard)

The deferred-deletion design above is not just defensive — P8 differential testing
proved pyalcs's in-place variant is **buggy**. pyalcs runs
`for cl in action_set: ... action_set.safe_remove(cl)` (`ClassifiersList.py:145-161`):
deleting an inadequate classifier mid-iteration makes Python's list iterator skip
the **next** action-set element, which is then never processed (no
`increase_experience`, no `set_mark`, no anticipation handling). This is a bug in a
**core learning primitive**, beyond the three orchestration bugs in
PROJECT_CONTEXT §4. Rust iterates a cloned `original_action_set` and defers
deletion, so it processes every member — the correct ACS2 behavior.

Consequences honored here:
- Rust is the **correct side**; do not transcribe the skip (§4/§J: re-derive cleanly).
- The P8 differential **excludes skip-tainted inputs** from the exact-match gate
  (detected via the survivor whose `exp` was not incremented) and counts them as a
  distinct bucket, separate from RNG exclusions. The component operations still
  agree (isolated `unexpected_case` matches Rust), so Rust's loop is the correct
  composition; only pyalcs's loop diverges.
- `p8_differential.rs::rust_processes_whole_action_set_where_pyalcs_skips_after_deletion`
  pins the correct behavior. See `reports/P8_differential.md`.
- **P9 note:** this can make Rust learn marginally more than pyalcs over a full run
  (it never drops an ALP-due classifier) — a known semantic gap, not a regression.

### P8 differential harness contract

`baseline/dump_differential.py` is the instrumented pyalcs oracle; it must run on a
COPY and never modify pyalcs. It emits three buckets — deterministic-kept (the
gate), RNG-excluded (`expected_case` ≥2 `get_differences` candidates, the sole ALP
RNG source, filtered analytically + 12-seed invariance), and pyalcs-bug-excluded
(above). Population comparison is canonical-sorted by `(condition, action, effect)`,
which is a valid unique key because `add_classifier` merges rather than duplicating.
Match/action/next-match sets are compared as ascending index lists (both sides build
from the same input array order). Part B (one explore episode) is **report-only**:
different RNG streams make exact agreement impossible, so it is an order-of-magnitude
sanity check, not an assertion. The cross-language learning-quality comparison is P9.

## P9 benchmark methodology (the speedup claim)

`acs2-bench` (bin) and `baseline/run_pyalcs_maze.py` run the **identical** §5 protocol
(500 explore @ ε=0.8, then 3×200 exploit; final-window mean steps; n_exp=10; GA OFF)
and emit the **same CSV schema** so `baseline/compare_bench.py` can join them.
Methodology constraints that make the timing claim valid:

- **Optimized Rust only.** The timed binary is `target/release/acs2-bench` built with
  `cargo build --release`. A debug build can read *slower* than CPython and would
  invert the result — never time `cargo run`/debug.
- **Sequential, uncontended.** The pyalcs and Rust timed runs never overlap (they
  contend for cores); run one, then the other, on the same machine.
- **Timed region is symmetric.** Only explore+exploit are timed; population/reliable
  metrics are computed *after* the timed region on both sides (pyalcs builds them
  post-`explore`/`exploit`; Rust reads `population()` after the loops).
- **`do_ga` is one flag on both sides** (`--do-ga`), default OFF for the first
  comparison (P9), so a single value sets GA identically (PROJECT_CONTEXT §5).
- **Std is population std (÷N, `pstdev`)** on both sides; **steps std is over the
  n_exp per-repeat final-window means**, not over individual trials.
- **Two speedup readings, both reported:** per-maze `t_py/t_rust` and the total-time
  `Σt_py/Σt_rust` (Woods100-dominated). The headline is the total-time ratio, labelled.
- **Correctness gate = order of magnitude** (`compare_bench.py` flags any maze whose
  exploit-steps ratio exceeds 2× as INVESTIGATE). Rust learning marginally *more*
  (smaller/cleaner population, equal-or-fewer steps) is expected from the P8 `apply_alp`
  skip, **not** a regression.
- **RNG is two injected ChaCha streams** (env reset + agent), both seeded per repeat;
  reproducible within Rust but not bit-identical to pyalcs's `random`/`numpy` (§5
  accepts this — the comparison is wall-clock + learning quality). See
  `reports/P9_comparison.md`.

## Other choices

- **No `cfg` field in `Classifier`** (unlike pyalcs). `beta` and the `theta_*`
  thresholds are threaded as method parameters. This makes `copy_from` a pure
  field copy and keeps the classifier free of a shared-config God object.
- **Alloc-free seams.** `ActionSelector::select` and `BootstrapEstimator::estimate`
  take `(&Population<N>, &[ClassifierRef])` rather than `&[&Classifier<N>]`, to
  avoid building a `Vec<&Classifier>` on every action selection / bootstrap
  estimate (§8: minimize per-step heap churn).
- **Const-generic genome length `N`.** Core carries no environment dimension;
  the maze fixes `N = 8` at the edge (`MAZE_PERCEPTION_LEN`).
- **Subsumption is a relational strategy module** (`acs2-core/src/learning/subsumption.rs`, added in P3),
  not methods on `Classifier`: free `is_subsumer(&Classifier, theta_exp, theta_r)`
  and `does_subsume(cl, other, theta_exp, theta_r)`, mirroring pyalcs
  `lcs/strategies/subsumption.py` (SPEC F.4). ALP (P4/P5) and GA (P5) reuse it.
  `Condition::subsumes` itself is the **symmetric** per-position permissive rule
  (`a==# || b==# || a==b`, identical to `does_match`) exactly as pyalcs
  `acs/Condition.py`; classifier-level subsumption is made asymmetric by the
  separate `is_more_general` (strict `specificity <`) guard inside `does_subsume`,
  not by `Condition::subsumes`.
- **`Symbol::Token(u8)` assumes a single-byte alphabet** (holds for maze codes
  `'0'/'1'/'9'`; fixtures also use `'2'`). Revisit if a non-maze environment with a
  multi-byte/wider alphabet is ever added.
- **`Symbol = enum { Wildcard, Token(u8) }`** (Copy/Ord). `Mark<N>` is
  `[BTreeSet<Symbol>; N]`. `Classifier` identity (`PartialEq`) is
  `(condition, action, effect)` only — implemented manually, no `Hash`.
- **RNG.** `acs2-core::support::rng::RandomSource` is the injected trait (object-safe:
  `gen_bool`, `gen_range`, `gen_unit`; `shuffle` is a free function). `ChaChaRandomSource`
  wraps `ChaCha8Rng` seeded via `seed_from_u64`. `rand`/`rand_chacha` use
  `default-features = false` so `getrandom`/OS entropy is **not** linked into the
  domain — determinism comes from the seed (§8), not entropy.

## Truncation contract — the trial loop has NO internal step cap (read before writing `Maze::step`)

Decided in P6, binding on P7. The ACS2 trial loop (`acs2-agents/src/acs2/mod.rs`,
`run_explore_trial` / `run_exploit_trial`) follows Gymnasium delegation: it has
**no internal iteration limit** and runs until the `Environment` sets
`terminated || truncated`. Consequences that `acs2-envs::Maze` MUST honor:

- **`Maze::step` MUST set `truncated = true` once the per-episode step count reaches
  that maze's registered `max_episode_steps`.** Per PROJECT_CONTEXT §5: **50** for
  Maze4/5/7 and Woods1; **500** for Woods100/101/102. Use each maze's registered cap.
- **The cap is per-maze data, stored with the geometry**, and must be **identical on
  the Rust runner and the pyalcs baseline** (`baseline/run_pyalcs_maze.py`) for the
  comparison to be valid.
- **If the maze never raises `truncated`, a deterministic exploit trial on a maze the
  frozen policy cannot solve will infinite-loop** — the loop has nothing else to stop
  it. This is not a safety net the agent provides; the environment owns it.

### Learning at an episode boundary

`trial::TruncationMode` is an agent-owned option shared by ACS2 and ACS2ER.
`Bootstrap` is the default of both `new` and `with_population`. An ended episode
still stops on either flag, but its learning target is `reward + gamma * V(next)`
when only `truncated` is true, and `reward` whenever `terminated` is true. Success
on the limit step therefore has bootstrap zero, as does a transition raising both
flags. Exploitation uses the same rule and still updates RL.

A truncated ACS2 exploration step forms the next state's match set, applies ALP,
reforms that set after covering/deletion, estimates the bootstrap and applies RL,
then GA. This is the same learning pass as a continuing transition, at the same
ALP/GA timestamp, without selecting another action or resetting first. Termination
keeps the old learning pass. No transition or ALP/GA update is dropped at a cap.

Select historical validation explicitly with
`.with_truncation_mode(TruncationMode::Pyalcs)` before learning or restoring a
checkpoint. This mode initializes the final exploration match set empty and
bootstraps zero on either ending flag, reproducing the former loop exactly.
P8 selects the pyalcs mode in its explicit time-limit regression; its original
761 primitive differential vectors have no ending flags. P11, the episode
differential and both P9 agents also select it in their own code. Maze parity
checks the environment only, so it has no agent mode to select. Single-goal
learning equivalence runs both agents in each mode, including the corrected one.
`tu_probe` selects pyalcs for its online learner; its historical HER sample
construction retains the old `done` rule. All five v2 logs were reproduced exactly
except `wall`, with the existing commands.

ACS2ER stores `done = terminated` by default and
`done = terminated || truncated` in pyalcs mode; replay still gates its bootstrap
and GA match set on that stored bit. The online loop ends on either environment
flag independently of `done`. A mode switch with a nonempty replay buffer is
refused because samples cannot be reinterpreted after their flags were folded.
Direct callers of `replay_learning_step` own the meaning of the `done` they supply.

The mode is absent from `Configuration`, `ReplaySample`, `AgentState`, the codec,
`checkpoint_identity` and `AgentOptions::describe()`. Capture/restore save learning
state, not this option; restore retains the caller's selected mode. A caller
resuming a historical capped run must explicitly choose pyalcs first: the codec
cannot identify the origin of an old `done` bit or convert it. MPX checkpoints
need no special selection because `multiplexer.rs` always returns
`terminated: true, truncated: false`; the unchanged reach regressions pass.

This contract interprets caps as external training limits on a continuing task,
following [Pardo et al. (ICML 2018)](https://proceedings.mlr.press/v80/pardo18a.html)
and [Gymnasium's time-limit guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
It does not turn an intrinsic finite-horizon objective into a continuing task;
such an objective needs remaining time in the observation and terminal horizon
semantics. Goal-task success within a short evaluation cap is a separate metric.

`acs2-agents/tests/truncation.rs` checks all four paths (ACS2 exploration/exploitation and
ACS2ER replay/exploitation), a sample actually replayed twice after warmup,
termination, both flags, success reward, constructor defaults, restore and the
buffer guard. It also compares complete population fields and RNG after truncated
and continuing exploration with GA off/on, and exercises next-match-set deletion
and quality changes. `acs2-agents/tests/goal_maze.rs` adds an actual cap-one goal success in every
path and mode. Deliberate mutations swapping modes, zeroing default truncation,
bootstrapping termination and ignoring ACS2ER truncation each failed a focused
test before being reverted. The P6 unreachable-goal regression keeps its original
step-count assertions in the corrected default; it never asserted a zero target.

### Short paired ACS2ER diagnostic (2026-09-27)

Maze4-v0, all 27 coordinate goals, cap 5, 10,000 environment steps per mode and
seed, agent/environment ChaCha streams 0/1. A final partial episode is truncated
when the exact budget runs out. Configuration is `default_protocol()` with
`epsilon=1`; GA/PEE/action planning off, subsumption on, ALP variant Pyalcs,
`u_max=100000`, beta/gamma 0.05/0.95. Replay buffer 256, warmup 64, three samples
per step. There are no exploit/evaluation episodes or relabeling. Uniform actions
keep the learning inputs paired; both modes have equal episode/success counts,
trajectory hashes and final population sizes for every seed.

The cap metric is the mean maximum change-anticipating fitness `q*r` for the
actual action/state just before truncation, read after that episode's replay.
The classifier metric is the final unweighted mean `r` over change-anticipating
classifiers. Values below are corrected default / pyalcs:

| Seed | Episodes / successes / truncations | Population | Cap action fitness | Final change-classifier r |
|---|---:|---:|---:|---:|
| 42 | 2086 / 192 / 1894 | 1497 | 147.685801 / 99.176314 | 330.047309 / 207.838022 |
| 43 | 2093 / 198 / 1895 | 1581 | 133.210605 / 90.070172 | 312.618406 / 205.506803 |
| 44 | 2076 / 180 / 1896 | 1561 | 121.501090 / 85.766218 | 295.705382 / 202.088062 |

These are short-run value differences under a random policy, not convergence,
policy superiority or steps-to-goal evidence. Equal training success is expected
at epsilon one. The diagnostic source and raw outputs are delivered outside the
checkout; this diagnostic changes no runner or archived measurement.

## P7 maze model — static geometry + agent coordinate (not matrix mutation)

Decided in P7. pyalcs's `gym_maze` mutates the matrix in place (old cell → PATH,
new cell → ANIMAT) and re-derives the agent position by scanning for the ANIMAT
marker (`abstract_maze.py`, `maze_impl.py`). `acs2-envs::Maze` instead keeps the
geometry **immutable** (`Vec<Vec<u8>>` of raw `0/1/9`) and tracks the agent as a
`(agent_row, agent_col)` pair. This is provably equivalent and alloc-free per step:

- The agent's own cell is never in its own 8-neighbour view, and every non-agent
  cell always equals its static geometry value, so perception can read the static
  grid directly. The ANIMAT marker the Python code writes is therefore never
  observed and need not be modeled.
- **Post-goal perception matches** because entering the reward leaves the agent
  coordinate *on* the reward cell (pyalcs's `get_animat_xy` returns the reward
  coordinate once no ANIMAT remains), so both sides read the reward cell's
  neighbours.

### Neighbour / move ordering — confirmed against source, not assumed

The eight offsets `N,NE,E,SE,S,SW,W,NW` use the **`maze_utils.adjacent_cell_values`
convention** (x = row, y = col):
`(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)`. `maze_impl.move` shares
this exact convention, so the **same offset table drives both perception and
transition** (`NEIGHBOUR_OFFSETS` in `maze/mod.rs`). The sibling helper
`maze_utils.get_possible_neighbour_cords` uses a *different* (x = col) ordering but
is reachable only from the off-by-default action-planning path — it is **not** used.

### Cell-code encoding — ASCII byte, matching `map(str, …)`

pyalcs stringifies cell codes (`abstract_maze.py:26` → `'0'/'1'/'9'`) and the agent
consumes `str` perceptions. `acs2-core`'s `Symbol::Token` holds the **ASCII byte**
(`tests/common/mod.rs` builds tokens via `value.as_bytes()[0]`). The maze emits
`Symbol::Token(b'0' + cell)` (= `b'0'/b'1'/b'9'`), **not** numeric `Token(0/1/9)`.
A numeric encoding compiles fine but would be silently rejected by `does_match` as a
P8 divergence — hence this note.

### Truncation off-by-one — gym 0.23 `TimeLimit` semantics

`Maze::step` increments `elapsed_steps`, then sets
`truncated = !terminated && elapsed_steps >= max_episode_steps`. A cap of 50 yields
exactly 50-step episodes; **if goal and cap coincide on the same step, `terminated`
wins and `truncated` stays false** (gym sets `TimeLimit.truncated = not done`). In
pyalcs mode both episode endings bootstrap zero; the corrected default bootstraps
only truncation. Steps-to-goal metrics also depend on this boundary.

### Differential probes (Gate P7)

`baseline/dump_maze_probes.py` (runs in the pyalcs venv; imports maze classes
**directly from `gym_maze.envs`** to sidestep the Woods `gym_woods` registration
entry-point) emits `fixtures/maze_probes.json`: per maze the full grid plus an
**exhaustive, seedless** probe set over (every path cell × 8 actions) — positions
are set explicitly, so no RNG enters the comparison. `done` is captured from the raw
env (no `TimeLimit` wrapper), i.e. termination only; truncation is covered by
separate Rust unit tests. `tests/maze_parity.rs` asserts embedded geometry ==
dumped grid (definitive matrix-match) and perception/transition/reward/terminated
parity. P7 ports **Maze4, Maze5, Maze7, Woods1 (cap 50), Woods100 (cap 500)** —
both cap values exercised; 888 probes total.

## Deliberate pyalcs-fidelity deviations from canonical ACS2 (Butz & Stolzmann)

These are NOT bugs and NOT representation choices — they are behaviours where pyalcs
under its shipped config diverges from canonical ACS2, and the Rust port reproduces
them ON PURPOSE so the P9 benchmark compares the same algorithm on both sides
(PROJECT_CONTEXT §2: port target is pyalcs-as-code, not the Butz paper). Collected
here as the fidelity ledger for the thesis and as the revisit-checklist for the
Actor-Critic stage, where the port target no longer applies.

- **ALP generalization disabled by `u_max = 100000` ON THE MAZE PATH** (SPEC J.5). The
  expected-case over-specialization generalization branches never execute under the shipped
  maze config, so maze ALP only specializes. This deviation still holds for the MAZE
  measured path (P8/P9 use `u_max = 100000`). The generalization while-loops are NO LONGER
  omitted: **M2b implements them** (pyalcs `alp.py:78-94` faithfully, plus a Butz
  child-generalization variant), self-gated by `u_max` behind `alp_gen_variant`; they fire
  only on the MPX path where `u_max` is lowered, and stay dead on the maze path. See the
  M2b section.
- **Exploitation ignores epsilon — always BestAction** (SPEC J.8, PROJECT_CONTEXT §4).
  The epsilon values in the exploit scripts are inert. Kept as a property of the
  measured algorithm.
- **`biased_exploration` is dead config** (SPEC J.3). EpsilonGreedy reads `epsilon` and
  discards the biased-exploration parameter; exploration is pure epsilon-greedy with no
  action-delay / knowledge-array bias, even though those strategy classes exist in
  pyalcs.
- **No generalization pressure under the benchmark config.** With u_max generalization
  dead AND GA OFF (the P9 protocol), structural learning is specialize-only. This is
  faithful to the tested pyalcs maze scripts; it is also why population counts stay
  high. Revisit if GA-ON or AC changes the regime.

Note: RL bootstrap on q·r is NOT in this list — SPEC J.6 confirms it MATCHES Butz, so
it is canonical, not a deviation. The four pyalcs bugs (the §4 hazards + the P8
apply_alp skip) are also NOT here — Rust does not reproduce those; it is the correct
side. This list is only behaviours Rust intentionally mirrors that depart from the
paper.

## M1 — Multiplexer (Task 2, phase 1)

M1 adds the Multiplexer (MPX) task as a NEW environment plus a NEW knowledge-evaluation
capability, reusing the P0–P9-validated `acs2-core` domain unchanged. The maze measured
path is byte-untouched: the only edits to existing files are additive `pub mod` lines
(`acs2-core/src/lib.rs`, `acs2-envs/src/lib.rs`) and an additive `Configuration::mpx()`
(`acs2-core/src/support/config.rs`); everything else is new files (`acs2-envs::multiplexer`,
`acs2-core::support::knowledge`, `acs2-bench/src/bin/mpx.rs`). All P3–P8 + maze-parity tests stay
green.

### MPX is anticipatory; the oracle is analytic, not differential

The percept is `[k input bits] + [1 trailing validation bit]`, `N = k + 1`. `reset()`
samples the k input bits via the injected RNG and pins the validation bit to 0; `step`
is single-step (`terminated = true` always), leaves the input bits unchanged, and on the
correct answer flips the validation bit 0→1 (reward 1000) — otherwise leaves it 0 (reward
0). So there is a real deterministic transition to anticipate. pyalcs's MPX env generates
states randomly per reset and ships NO knowledge harness, so there is no enumerable
transition set to diff against (unlike the maze's P7/P8 probes). M1 therefore validates
against CLOSED-FORM truth: `get_correct_answer` (address-bits-first, MSB-first,
`data[address]`) is pinned by the exact pyalcs `gym_multiplexer/tests/test_utils.py`
3-/6-/11-bit vectors ported as unit tests. "Better accuracy" does not exist for MPX —
knowledge has a hard ceiling at 1.0 reached by every correct implementation.

### `N = k + 1` enforced by a const fn on a monomorphized path

`control_bits_for(N)` (a `const fn`) inverts `N = control_bits + 2^control_bits + 1` and
`panic!`s at const-eval for any N that is not a valid multiplexer size. `Multiplexer<N>`
references `Self::CONTROL_BITS` inside `new()` so the assertion lands post-monomorphization
(associated consts are lazily evaluated — an unreferenced one would not fire). The
`define_multiplexers!` macro instantiates the explicit set by CONTROL BITS, deriving
`N = c + 2^c + 1`, so N is never hand-typed. A runtime backstop test asserts perception
length == k+1 for every instantiated size.

**Size-set correction (137 → 135).** The M1 prompt lists the MPX set as
`{6,11,20,37,70,137}` → `N ∈ {7,12,21,38,71,138}`. `137` is not a valid multiplexer
input size: `k = c + 2^c` gives `135` at `c = 7` (`N = 136`), never `137` — so
`control_bits_for(138)` would (correctly) panic. The canonical LCS multiplexer sequence
is `3,6,11,20,37,70,135`. M1 therefore instantiates `{6,11,20,37,70,135}` →
`N ∈ {7,12,21,38,71,136}` (`Mpx6..Mpx135`). This is the const-assertion doing its job,
and is consistent with PROJECT_CONTEXT §2 (correctness over reproducing a typo) and the
M1 priority clarification (closed-form truth beats matching any artifact).

### Knowledge metric — env-agnostic core fn + MPX transition generators

- `acs2-core::support::knowledge` (pure, zero env knowledge): `Transition<N> { p0, action, p1 }`
  and `anticipation_fraction(population, theta_r, transitions)` — the fraction of
  transitions for which SOME reliable (`q > theta_r`) classifier `predicts_successfully`
  (`action` match ∧ `does_match(p0)` ∧ `does_anticipate_correctly(p0,p1)`). This mirrors
  pyalcs `_maze_knowledge` / `Classifier.predicts_successfully` exactly, retargeted from
  maze transitions to MPX (input × action) pairs.
- `acs2-envs::multiplexer` builds the MPX transitions: `exhaustive_transitions` (all
  `2^k` inputs × 2 actions) and `sampled_transitions` (fixed-seed, WITH REPLACEMENT).
- **`exhaustive_knowledge` (fast exact bitset).** The naive per-transition × per-classifier
  scan is `O(2^(k+1) × |reliable|)` — pathological for the LARGE specialize-only MPX
  populations (see below). Instead, iterate reliable classifiers and mark the
  `(input, action)` cells each covers into a `2^(k+1)`-bit set; popcount at the end. Cost
  ≈ Σ over reliable of `2^(free input positions)` ≈ `|reliable|` when classifiers are
  specialized (the actual regime) — instant. This is EXACT enumeration (every pair
  evaluated), satisfying the gate's "exhaustive"; a unit test pins
  `exhaustive_knowledge == anticipation_fraction(exhaustive_transitions)` on a trained
  k=6 population and a synthetic k=11 population. Two silent-corruption edges baked in: a
  classifier whose effect specifies any INPUT position covers nothing (inputs never
  change); a classifier whose condition pins validation = 1 never matches `p0`
  (validation is always 0 in `p0`).
- `evaluate_knowledge`: exhaustive (fast bitset) for `k ≤ 20`, sampled for `k ≥ 37`.

**Sampler gate (the only checkable place).** The sampled estimator must agree with
exhaustive at k=11 AND k=20. The test runs on a SYNTHETIC ~50%-coverage population (four
reliable classifiers keyed on input bit 0: a change predictor + a no-change predictor per
action), which yields EXACTLY 0.5 exhaustively (non-vacuous — a converged 1.0 population
would make the test trivially pass). With 200 000 sampled inputs the binomial band is
sub-percent; tolerance 0.005.

### NAMED HAZARD — `does_anticipate_change` vs `does_anticipate_correctly`

These look interchangeable and are NOT. Conflating them is the M2 / Actor-Critic trap.

- `does_anticipate_change` (`effect.specify_change()`) gates ACTION SELECTION:
  `action_selection::best_change_anticipating_action` (exploit/BestAction and the greedy
  branch of EpsilonGreedy) considers ONLY change-anticipating classifiers. No-change
  classifiers are invisible to it.
- `does_anticipate_correctly` is what the KNOWLEDGE metric uses, and it CREDITS the
  no-change (identity) transition: for the wrong action `p1 == p0`, an all-wildcard-effect
  reliable classifier anticipates correctly. Without this, the wrong-action half of the
  pairs is never credited and knowledge silently caps at 0.5 masquerading as a learning
  plateau. The ceiling is 1.0 by construction; `acs2-core::support::knowledge` tests
  (`change_only_population_caps_at_half`, `wildcard_effect_credits_identity_transition`)
  pin this.

Timed-region invariant. The "knowledge is computed outside the timed region" property
holds SOLELY because the bench computes the metric AFTER the timer wraps explore+exploit
(the P9 timed-region symmetry), and never calls it inside the learner loop. It does NOT
rest on any "reliability is frozen" argument: reliability (`q > theta_r`) is driven by
ALP's q-updates (`q += beta·(1-q)` on correct, `q -= beta·q` on incorrect), which fire
THROUGHOUT explore — the phase where knowledge is actually learned. RL
(`apply_reinforcement_learning`) moves only `r`/`ir`, never `q`; that is true but
irrelevant to the timing invariant (q is merely quiescent in exploit, which runs no ALP).

### M1 results and the k=20 anticipation/covering INVESTIGATE signal

Trial schedule anchored to the published ACS2 boolean-multiplexer protocol (explore
ε = 0.8, single-step trials, GA OFF, `u_max = 100000`). There is no `multiplexer_11.yaml`
in the repo to mirror — that is an M2 cpu_single artifact (GA-on, 1000/−1). Per-size
explore budgets are ordered `6 < 11 < 20`; the literature figures assume GA-ON
generalization, whereas M1 is GA-OFF specialize-only, so MORE explore is expected.

| size | explore (measured) | knowledge | reliable pop | mean spec / N |
|------|--------------------|-----------|--------------|---------------|
| 6    | 20 000             | 1.0 (min 1.0) | ~260      | 5.63 / 7      |
| 11   | 400 000            | 1.0 (min 1.0) | ~4 380     | 9.01 / 12     |
| 20   | —                  | INVESTIGATE   | explodes   | 20.5 / 21     |

(`specificity()` counts over all N condition positions; the compact rule a generalizing
ACS2 would form specifies only ~`control_bits + 1` of them — the measured 9/12 and 20.5/21
are the over-specialization that specialize-only produces.)

k=6 and k=11 reach knowledge = 1.0. **k=20 cannot, in the M1 GA-OFF specialize-only
regime, and this is a measured anticipation/covering signal, not an implementation
defect.** With ALP generalization dead (`u_max = 100000`) and GA OFF, structural learning
is specialize-only: reliable conditions specialize to ~full length (mean specificity
20.5/20 at k=20 — one classifier per input), so the population scales with the `2^k` input
space. Measured at k=20: 168 956 classifiers after just 2 000 explore trials
(knowledge 0.134), with per-trial cost growing as the macro population explodes. Reaching
1.0 would require ~`2^21` reliable classifiers and a budget many orders beyond any generous
multiple of the literature figure — infeasible. Per the M1 tuning boundary, the budget is
NOT inflated; k=20 is reported as INVESTIGATE. This is precisely the spec author's
"compactness is a reach concern (M2)" framing: M2's generalization (lower `u_max` + the
ALP generalization while-loops, and/or GA-ON) is what forms compact MPX rules. The fast
`exhaustive_knowledge` metric stays tractable even on the exploded 169k population (~2 s),
so the evaluator is validated independently of the learning wall. `Mpx20/37/70/135`
compile and instantiate (const-generic story intact, perception-length test green); they
are simply not in the default bench run.

The MPX bench is a SEPARATE binary (`acs2-bench/src/bin/mpx.rs`); the maze bench
(`src/main.rs`) is untouched, so the P9 maze numbers cannot move. Default run = sizes
`{6, 11}`; `--sizes`, `--explore-trials`, `--skip-knowledge` are available for probing.

## M2a — Multiplexer with GA-on generalization (Task 2, phase 2a)

M2a turns genetic generalization ON (`do_ga=true`) keeping every other M1 parameter,
crucially `u_max=100000` (so ALP still ONLY specializes — generalization comes SOLELY
from GA), and asks whether canonical GA-on ACS2 compactifies MPX and how far up in k it
reaches. The metric is COMPACTNESS, not just knowledge. All GA parameters are the
canonical pyalcs ACS2 defaults — M2a is purely the `do_ga` flag, zero new tuning:
`theta_ga=100` (`lcs/agents/acs2/Configuration.py:18`; SPEC §E.1), `mu=0.3`, `chi=0.8`,
`theta_as=20`, `theta_exp=20`, `do_subsumption=true`. Rust does NOT reproduce pyalcs's
inferred GA-deletion bug (SPEC §E.4 `cl.is_marked` bound-method): `acs2-core/src/learning/ga.rs:116` calls the
method correctly — Rust is the correct side.

Additive changes only: `--do-ga` on `mpx.rs`; a new `acs2-bench/src/bin/mpx_reach.rs`
(reach + per-component memory + 4-way verdict, with `--time-cap-secs`); `libc` dep on the
bench crate (for `getrusage` peak-RSS). `acs2-core/src/learning/ga.rs`/`acs2-core/src/learning/subsumption.rs`/`acs2-agents/src/acs2/mod.rs` and the maze
measured path are untouched; P5 GA, P3 subsumption, P8 differential, and maze-parity tests
all stay green, and the maze P9 learning metrics reproduce BYTE-IDENTICAL (GA flag keeps
the maze bench on GA-off).

### GA-on compactifies and clears the M1 wall (gate, n_exp=10)

GA-on reaches knowledge=1.0 on MPX-6/11/20 (10/10 each), driving reliable-classifier
condition specificity toward the compact `a+1` and collapsing the reliable population by
orders of magnitude vs M1 specialize-only:

Knowledge on gate sizes 6/11/20 is **exhaustive-exact** (all 2^k×2 pairs enumerated via
the M1 fast bitset, `k≤20`), so "1.0" here means *every* pair is correctly anticipated,
not a sampled estimate:

| k  | knowledge (min, X/10) | reliable spec (→a+1) | reliable pop (GA) | M1 specialize-only |
|----|-----------------------|----------------------|-------------------|--------------------|
| 6  | 1.0 (10/10)           | 3.04±0.07 (a+1=3)    | 28.1±2.3          | 259.8              |
| 11 | 1.0 (10/10)           | 4.15±0.18 (a+1=4)    | 56.7±3.3          | 4380               |
| 20 | 1.0 (10/10)           | 5.24±0.25 (a+1=5)    | 88.6±3.4          | infeasible (exploded) |

This is NOT the HARD FAIL (knowledge=1.0 with full specificity / ~2^k population): the
reliable population is compact (specificity ≈ a+1, count ≈ 3·2^(a+1), four orders below
2^k at k=20). k=20 — which specialize-only structurally could not reach (M1) — is
solved. Budgets (schedule-tuned to reach 1.0, GA params untouched): k6=20k, k11=200k,
k20=300k. GA-on is also FASTER than M1 specialize-only at equal k (k=11: 200k trials in
~2s vs M1 400k in ~20s) because the population stays small. Results: `reports/mpx_rust_ga.csv`
(M1 baseline preserved in `reports/mpx_rust.csv`).

### Reach (k=37/70/135): boundary found — race won through 37, lost at ≥70

Trials cap for the reach 4-way verdict = **M1-empirical specialize-only extrapolation ×10,
a generous non-convergence proxy — NOT a GA-on budget prediction, NOT literature.** Fit:
M1 same-protocol convergence (k=6→20k, k=11→400k, Δk=5 → ×20) modelled as trials ∝ 2^k,
anchored at k=6 → `estimate(k)=20000·2^(k−6)`; cap = `estimate·10 = 200000·2^(k−6)`
(k=37 ≈ 4.3×10¹³; k=70/135 exceed u64 → clamped to u64::MAX). Deliberately so loose that
MEMORY (5.6 GB RSS = 70% of this 8 GB machine) or TIME (per-repeat wall cap) bind first.
Unold's GECCO Companion '26 figure of 500 exploration episodes is the only in-repo
literature budget and is cited as CONTEXT only, so it is not the anchor. (An earlier
version of this note attributed a `u_max=1`, ε=0.1 protocol to that figure — that was
FALSE. The Unold PDFs never mention `u_max`; the `u_max=1` traces to
`reference/ALCS/experiments/configs/multiplexer_11.yaml`, where per ALCS's own
`parameter_guide.md:89` it means "max attributes in covering" — a DIFFERENT semantic that
is inert/print-only in the ALCS backend and never reaches `expected_case`. It is neither
the Unold paper's figure nor a pyalcs `expected_case` `u_max`.) Verdicts are four SEPARATE
outcomes, never merged: SUCCESS / TRIALS-LIMITED / MEMORY-LIMITED / TIME-LIMITED.

Reach knowledge (k=37/70/135) is the **sampled** estimator (50k inputs; exhaustive is
infeasible at these N), gate-validated against exhaustive at k=11/20 (M1). Reliable
spec/count are measured at the verdict by the reach bin:

| k   | verdict (n)        | knowledge | reliable | reliable spec     | peak macro | peak RSS | mechanism |
|-----|--------------------|-----------|----------|-------------------|------------|----------|-----------|
| 37  | SUCCESS (3/3)      | 1.0       | 163–168 (mean 166) | 7.14–8.32/38 (mean 7.91; a+1=6) | ~34k | 0.08–0.11 GB | GA wins — compact, 1.0 |
| 70  | TIME-LIMITED (3/3) | 0.0004–0.0071 | 57–109 (mean 76) | 46.35–67.97/71 (≫ a+1=7) | ~78–81k | 0.27 GB | RACE LOST |
| 135 | TIME-LIMITED (1)   | 0.0000    | 62       | 135.94/136        | 30.4k      | 0.36 GB  | RACE LOST |

(All rows produced by the same current `mpx_reach` binary; k=37 and k=70 are n_exp=3 at a
unified per-row time cap — k=37 480 s, k=70 600 s.) k=37 is MEASURED compact (mean spec
7.91/38 across 3 seeds — far from full 38, modestly above the ideal a+1=6), corroborating
the counting argument: knowledge=1.0 over 2^37 inputs is impossible with per-input
classifiers, so the ~166 reliable rules must each generalize over ~2^29 inputs. k=70 spans
3 distinct seeds {42,43,44} at a unified 600 s cap: all TIME-LIMITED, all knowledge≈0
(0.0004–0.0071), reliable 57–109, all with spec 46.35–67.97/71 — ≫ the compact a+1=7; a
separate fixed-budget diagnostic also showed reliable FROZEN at 58 across 20k/50k/100k
trials at spec 70.84/71. The boundary contrast is crisp and measured:
**k=37 mean spec 7.91/38 → 1.0** vs **k=70 spec 46–68/71 → ≈0**.

**Largest k reaching knowledge=1.0 (compact): k=37.** At k≥70 the generalize-vs-specialize
race is LOST: the few reliable classifiers that stabilize are heavily OVER-SPECIALIZED
(spec 46–68/71 at k=70, 135.94/136 at k=135 — i.e. ≫ the compact a+1, up to nearly
full N, like M1 specialize-only), so only ~57–109 near-per-input rules ever stabilize and
they cover ≈0% of the 2^k space → knowledge≈0. This is the rare-action-set-visitation race
realized: ALP specializes a rule toward full length before GA generalizes it; once
near-fully specialized it matches ≈1/2^k inputs, so its action set is essentially never
revisited, GA's trigger (`time − mean(tga) > theta_ga`) almost never fires on it, and it
can never be generalized back. The q/2 child-halving compounds it. **It is NOT a GA bug**
(GA generalizes correctly through k=37) and **NOT a memory bound**: at both k=70 and k=135
the binding limit is the RACE (TIME-LIMITED at peak RSS 0.22/0.36 GB — far below the 5.6 GB
cap; the population never approaches the N=136 memory pop-threshold of ~1.44M in the time
budget). Precise scope: *canonical GA-on ACS2 compactifies MPX through k=37 (knowledge=1.0,
general rules); the generalize-vs-specialize race is lost at k≥70 (reliable frozen
fully-specialized, knowledge≈0, race-bound not memory/trials-bound).* This is the
pre-authorized FOUND BOUNDARY (a measured result, budget NOT inflated) and it motivates
**M2b: ALP-generalization via lower `u_max`**, which generalizes inside `expected_case`.
(An earlier version of this note claimed ALP-gen is "immune to the race that defeats GA
here" — that was FALSE. ALP runs on the PREVIOUS action set (SPEC D), so a near-fully-
specialized rule reaches ALP as rarely as it reaches GA; ALP-gen is still action-set-
revisitation-bound. Its actual advantage over GA is that it fires on EVERY action-set
visit — no `theta_ga` gate — and generalizes DIRECTIONALLY, mark-driven via
`get_differences`/`u_max`, rather than by random mutation. Whether that pushes the
boundary past k=37 is the empirical question M2b answers, not an assumption either way.)
Raw logs (all current `mpx_reach` binary): `reports/mpx_reach_37.txt` (n_exp=3, 480 s cap),
`mpx_reach_70.txt` (n_exp=3 seeds {42,43,44}, unified 600 s cap), `mpx_reach_135.txt` (n_exp=1, 360 s cap).

### Per-component memory — the M3 packing target, measured

`size_of` decomposition of `Classifier<N>` at each reached k (`mpx_reach` component bench).
`Mark<N> = [BTreeSet<Symbol>; N]` dominates and its share GROWS with N, while condition and
effect (`[Symbol; N]`, 2N bytes each) stay small:

| k (N)     | condition | effect | Mark (stack) | classifier | Mark share |
|-----------|-----------|--------|--------------|------------|------------|
| 20 (21)   | 42 B      | 42 B   | 504 B        | 672 B      | 75.0%      |
| 37 (38)   | 76 B      | 76 B   | 912 B        | 1152 B     | 79.2%      |
| 70 (71)   | 142 B     | 142 B  | 1704 B       | 2072 B     | 82.2%      |
| 135 (136) | 272 B     | 272 B  | 3264 B       | 3896 B     | 83.8%      |

Measurement (not intuition) confirms the large-N ceiling is `Mark`: at N=136 a per-classifier
`[BTreeSet;136]` is 3264 B of 3896 B (84%), and the empty-`BTreeSet` stack footprint scales
linearly in N. These `size_of` shares are **stack-only and therefore a LOWER bound** on
Mark's true weight: a populated `BTreeSet` allocates heap nodes on top. Empirically at k=135
the reach run held ~30.4k classifiers at peak RSS 0.36 GB ≈ 11.8 KB/classifier vs the 3896 B
stack size — i.e. ~8 KB/classifier of heap, much of it Mark B-tree nodes — so the real Mark
share exceeds 84%. **M3 packing should target `Mark` first** (e.g. a bitset / small-set
representation), not condition/effect. This is also why the reach RSS-cap pop-threshold is
N-dependent (`5.6 GB / size_of(Classifier<N>)`: 8.3M at k=20 → 1.44M at k=135 — itself an
over-estimate of true capacity, since it ignores Mark heap).
## M2b — Multiplexer with canonical ALP generalization (Task 2, phase 2b)

M2b turns on the canonical ALP over-specialization generalization branch (pyalcs
`alp.py:78-94`), DEAD in M1/M2a because `u_max = 100000`. It is a canonical-PORT phase:
the branch is transcribed faithfully, not modified. Two variants are shipped behind
`Configuration::alp_gen_variant` (`AlpGenVariant::{Pyalcs, Butz}`), self-gated by `u_max`
(no `do_alp_gen` bool — the branch is unreachable at `u_max = 100000`, exactly as pyalcs
expresses it), so the maze path stays on `u_max = 100000` and byte-identical (below):

- **A = Pyalcs (anchor).** Faithful transcription of `alp.py:78-94`: generalizes the
  PARENT classifier IN PLACE (the live population member), counting only
  `specified_unchanging_attributes` (condition-specified ∧ effect-wildcard); the child is
  snapshotted before the loops (`copy_from`, `alp.py:76`) and is NEVER generalized — it is
  only prevented from over-specializing by the shrinking `diff`. The coin-flip asymmetry
  (heads unconditionally decrements `no_spec_new`; tails decrements `no_spec` only if a
  parent generalization succeeded) is ported verbatim.
- **B = Butz (canonical-algorithm variant).** Per `articles/butz_algorithm.pdf` EXPECTED
  CASE: generalizes the CHILD (`child.C`), counting FULL condition specificity, any
  specified position eligible. This is a DELIBERATE DEVIATION from the pyalcs source lines,
  flagged as a separate mode — not a modification of A.

The A-vs-B divergence is a first-class finding, the same class as the four pyalcs bugs in
the deviations ledger: **does the widely-used pyalcs variant (parent-generalization)
compactify the reliable population the knowledge metric measures, or is child-compaction a
property only the Butz variant achieves?** GA is ON and EQUAL across A and B (see below),
so the A−B difference is attributable purely to the ALP variant.

### GA must stay ON: GA-off + ALP-gen is a MEASURED runaway (not run)

M2b keeps M2a's `do_ga = true`. This is not incidental — it was FORCED by measurement.
With GA OFF and ALP-gen ON, the Pyalcs parent-generalization mutates a reliable parent to
be MORE general, so the parent no longer subsumes its own specialized child; the child is
then ADDED instead of absorbed, and with GA off there is NO `theta_as` action-set deletion
pressure at all. The population grows super-linearly and the run becomes computationally
infeasible: MEASURED to not complete even a few hundred trials at k=11 (k=6 survives only
because 2^6 saturates). GA-on restores the deletion pressure and bounds the population
(k=11: 5000 trials in 0.34 s; k=20 300k trials in ~9.7 s). This is an artifact of the
GA-off CONFIG removing deletion pressure, not a pyalcs bug and not a port bug — but it is
why M2b = GA-on + ALP-gen (mirroring M2a), never GA-off.

### u_max is a DERIVED hyperparameter (no citable value exists)

No source in the repo gives a pyalcs-semantic `u_max`. Butz's algorithmic description
defines `umax` but gives NO experimental value; the Unold PDFs never mention `u_max`; the
`u_max=1` seen in `reference/ALCS/.../multiplexer_11.yaml` means "max attributes in
covering" (ALCS `parameter_guide.md:89`), a DIFFERENT semantic that is inert/print-only in
the ALCS backend and never reaches `expected_case`. So `u_max` for MPX is a DERIVED choice,
labelled not-literature, same honesty rule as the M2a trials cap. It bakes in
solution-structure knowledge (the compact MPX rule specifies `a` address + 1 data bit); the
`u_max` sweep is a SEPARATE study, not M2b. Maze keeps `u_max = 100000`.

Derivation principle: branch A fires when the variant's own count `>= u_max`, so set
`u_max` to the tightest value that (i) does NOT fire on the compact rule and (ii) DOES fire
at one-redundant. The two variants count differently, so they derive DIFFERENT `u_max`:

| quantity | Pyalcs (unchanging count) | Butz (full condition count) |
|---|---|---|
| compact no-change rule | `a+1` | `a+1` |
| compact change rule (validation bit in condition) | `a+1` (bit is CHANGING → excluded) | `a+2` (bit counted) |
| **derived `u_max`** | **`a+2`** (`control_bits+2`) | **`a+3`** (`control_bits+3`) |

The change rule specifies the validation/answer bit in its condition (`Classifier::
specialize` sets `condition[N-1] = p0[N-1]`); Butz's full count includes it, pyalcs's
unchanging count does not — hence B's `u_max` is one higher. Per-k values: Pyalcs
{k6→4, k11→5, k20→6, k37→7, k70→8, k135→9}; Butz {5,6,7,8,9,10}.

### Gate (n_exp=10, GA-on + ALP-gen): knowledge=1.0 holds, specificity converges CLEANER

Both variants hold knowledge=1.0 (exhaustive-exact, 10/10) on MPX-6/11/20 — the regression
check passes — AND drive reliable-condition specificity CLOSER to the ideal `a+1` than M2a's
GA-alone random mutation:

| k  | knowledge | Pyalcs spec (u_max=a+2) | Butz spec (u_max=a+3) | M2a GA-alone spec | ideal a+1 |
|----|-----------|-------------------------|-----------------------|-------------------|-----------|
| 6  | 1.0 (10/10 both) | 3.00±0.01 | 3.02±0.03 | 3.04±0.07 | 3 |
| 11 | 1.0 (10/10 both) | 4.00±0.00 | 4.00±0.01 | 4.15±0.18 | 4 |
| 20 | 1.0 (10/10 both) | 5.02±0.03 | 5.00±0.00 | 5.24±0.25 | 5 |

Reliable counts (Pyalcs / Butz / M2a): k6 27.5 / 28.2 / 28.1; k11 56.0 / 57.8 / 56.7;
k20 88.3 / 92.3 / 88.6. Both variants converge to `a+1` essentially exactly (Butz marginally
tighter at k20: 5.00 vs 5.02), vs GA-alone's ~0.04–0.24 excess. **Cleaner generalization at
equal k is CONFIRMED** — canonical ALP-gen approaches the ideal more tightly than GA's
random mutation, as theory predicts. Results: `reports/mpx_m2b_pyalcs.csv`,
`reports/mpx_m2b_butz.csv`.

### Reach k=37: SUCCESS, and MUCH cleaner than GA-alone (spec ~6.0 vs 7.91)

At the M2a boundary k=37 (a+1=6), both variants reach knowledge=1.0 (3/3 SUCCESS) with
specificity at the IDEAL, vs M2a GA-alone's mean 7.91/38 (~2 redundant):

| variant | verdict | knowledge | reliable | spec (/38) | vs M2a GA-alone |
|---|---|---|---|---|---|
| Pyalcs (u_max=7) | SUCCESS 3/3 | 1.0 | 144–156 | 6.01–6.05 (mean ~6.03) | 7.91 |
| Butz (u_max=8)   | SUCCESS 3/3 | 1.0 | 144–161 | 6.00–6.01 (mean ~6.00) | 7.91 |

k=37 reach delta vs GA-on baseline: reach UNCHANGED at k=37 (both SUCCESS, as GA-alone),
but specificity delta is large and favourable: **−1.9 spec (6.0 vs 7.91)** — ALP-gen removes
the ~2 redundant specializations GA leaves. Logs: `reports/mpx_m2b_reach37.log`.

### Reach k=70: the M2a freeze is BROKEN — compact rules, coverage time-bound (not race-lost)

M2a GA-alone LOST the generalize-vs-specialize race at k=70: reliables froze
fully-specialized (spec 46–68/71, ≫ a+1=8) with knowledge≈0 (0.0004–0.0071). Both M2b
ALP-gen variants shatter that freeze — reliables stay COMPACT near the ideal a+1=8, and
knowledge is orders of magnitude higher, though neither reaches 1.0 in the 600 s cap
(TIME-LIMITED, 3/3 ALL AGREE, both variants):

| variant | verdict (n=3) | knowledge | reliable | spec (/71) | peak RSS |
|---|---|---|---|---|---|
| M2a GA-alone | TIME-LIMITED | 0.0004–0.0071 | 57–109 | 46.35–67.97 (frozen) | 0.27 GB |
| Pyalcs (u_max=8) | TIME-LIMITED | 0.135–0.241 (mean ~0.17) | 75–110 | 8.63–9.79 (mean ~9.2) | 0.13 GB |
| Butz (u_max=9)   | TIME-LIMITED | 0.208–0.268 (mean ~0.24) | 203–223 | 8.52–8.75 (mean ~8.6) | 0.12 GB |

This is the M2b headline. The k=70 boundary CHANGES CHARACTER: under GA-alone it is a
race-lost freeze (reliables fully specialized, ~1/2^70 match fraction, action set never
revisited, knowledge≈0); under ALP-gen it is compact-but-coverage-incomplete (reliables at
spec ~a+1, knowledge climbing to 0.17–0.24 in the same wall-clock, still TIME-LIMITED). The
peak RSS (0.12–0.13 GB, far below the 5.6 GB cap) confirms the limit is genuinely TIME, not
memory — as it was for M2a, but now with compact rather than frozen rules. This is exactly
the mechanism predicted: ALP-gen fires on EVERY action-set visit (no theta_ga gate) and
generalizes DIRECTIONALLY (mark-driven), so a rule that specializes toward full length is
generalized back before it freezes — the freeze GA could not escape (theta_ga almost never
fires on a near-fully-specialized rule whose action set is never revisited).

**A-vs-B at k=70 — the raw gap is a `u_max` + seed CONFOUND; freeze-break is variant-
independent.** The 3-seed means (Pyalcs know ~0.17 spec ~9.2 rel ~90; Butz know ~0.24 spec
~8.6 rel ~215) ran Pyalcs at `u_max=a+2` and Butz at `u_max=a+3`, so they differ in BOTH the
variant AND the threshold. A confound-controlled isolation (k=70, seed 42, both variants ×
both thresholds; `reports/mpx_m2b_reach70_confound.txt`) resolves it:

| config (seed 42) | knowledge | reliable | spec (/71) |
|---|---|---|---|
| Pyalcs @ a+2 (correct) | 0.241 | 110 | 8.63 |
| Pyalcs @ a+3           | 0.246 | 257 | 9.80 |
| Butz @ a+2             | 0.024 | 8   | 7.38 (collapse) |
| Butz @ a+3 (correct)   | 0.256 | 203 | 8.58 |

Findings: (1) **knowledge is variant-independent** (~0.24–0.26 across all valid cells — the
"0.24 vs 0.17" gap was seed noise; the freeze-break does NOT depend on parent-vs-child).
(2) **Butz collapses at a+2** (knowledge 0.024, 8 reliable) — its full count fires branch A
on its own compact change rule and strips a needed bit, CONFIRMING why Butz derives a+3;
Pyalcs works at the tighter a+2, so **Pyalcs tolerates a tighter threshold**. (3) At equal
`u_max=a+3` Butz gives tighter conditions (8.58 vs 9.80) but FEWER reliables (203 vs 257) —
so "more reliable rules" was a threshold artifact that flips. Net: the parent-vs-child
divergence is a first-class *implementation* choice (pick one, derive its `u_max`), but the
separable variant effect is threshold tolerance + modestly tighter Butz conditions at equal
threshold — NOT a Butz sweep, and NOT the source of the freeze-break.
Logs: `reports/mpx_m2b_reach70.log`, `reports/mpx_m2b_reach70_confound.txt`.

### Reach k=135: beyond reach — no reliable rules form in budget (both variants)

At k=135 (a+1=9), neither variant forms ANY reliable classifier within the 360 s cap
(n=1, TIME-LIMITED): Pyalcs 324.5k trials, Butz 188k trials, both knowledge=0,
**reliable=0** (the reported spec=0.00/136 is the empty-set mean — no reliable rules, NOT
spec 0). Peak RSS 0.26 / 0.38 GB, far below the 5.6 GB cap: TIME-bound, not memory-bound.
Contrast M2a GA-alone, which formed 62 FULLY-SPECIALIZED reliable rules (spec 135.94/136,
knowledge 0) — different mechanism, same knowledge=0: GA froze 62 per-input rules; ALP-gen
churns general candidates none of which accumulate enough experience (q>theta_r=0.9) over
2^135 in 188–324k trials. k=135 is beyond reach for both under this budget.
Logs: `reports/mpx_m2b_reach135.log`.

### Reach summary and the boundary delta vs GA-on k=37

| k   | GA-alone (M2a)                  | Pyalcs ALP-gen              | Butz ALP-gen               |
|-----|---------------------------------|-----------------------------|----------------------------|
| 37  | SUCCESS, spec 7.91              | SUCCESS, spec ~6.03         | SUCCESS, spec ~6.00        |
| 70  | TIME-LIM, spec ~57, know ≈0     | TIME-LIM, spec ~9.2, know ~0.17 | TIME-LIM, spec ~8.6, know ~0.24 |
| 135 | TIME-LIM, 62 rel spec 135.9     | TIME-LIM, 0 reliable        | TIME-LIM, 0 reliable       |

**Largest k at knowledge=1.0: k=37 for both variants — the SAME k as GA-alone.** So the
reach-to-1.0 boundary is NOT pushed by k. The M2b gains are on the OTHER two axes the gate
asks about:
1. **Specificity delta at equal k (k=37): −1.9 (spec ~6.0 vs GA-alone 7.91).** ALP-gen
   converges to the ideal a+1=6; GA-alone leaves ~2 redundant. Cleaner generalization
   confirmed, both variants, tightest for Butz.
2. **k=70 boundary character delta:** GA-alone's race-lost freeze (spec ~57, knowledge ≈0)
   becomes ALP-gen's compact-but-coverage-incomplete (spec ~a+1, knowledge 0.17–0.24).
   Same TIME-LIMITED verdict, radically healthier state — a change in KIND, not just degree.

This is the pre-authorized FOUND BOUNDARY, reported as measured (budget NOT inflated). The
precise scope: *canonical ALP-gen (both variants) reaches knowledge=1.0 through k=37 with
IDEAL specificity (a+1), strictly cleaner than GA-alone; at k=70 it BREAKS the
generalize-vs-specialize freeze that defeats GA (compact rules, knowledge lifted from ≈0 to
~0.2) but remains TIME-bound short of 1.0; at k=135 no reliable rule forms in budget.* The
KNOWN SUBTLETY is borne out: ALP-gen runs on the previous action set, so it is NOT free of
action-set revisitation — k=70/135 remain time-bound — but its every-visit, mark-directional
generalization removes the FREEZE that made GA's boundary a hard wall, which is the
motivation for the thesis's prioritization/ER mechanism.

### Maze P8/P9 UNCHANGED — byte-identical by construction

The `u_max` flag keeps the maze path on `u_max = 100000`, so the ALP-gen branch is
unreachable and adds ZERO RNG draws on the maze path (the `else` while-loop runs zero
iterations; verified by the m2b_alp_generalization `disabled_u_max` fixture). Reproduced:
- **P8 differential: 761/761 cases, zero divergence** (2519 classifier assertions;
  `p8_differential` green under `default_protocol`, `u_max = 100000`).
- **P9 maze learning metrics: byte-identical** — `acs2-bench` default run (GA-off, n_exp=10,
  seed 42, 500 + 3×200) matches `reports/bench_rust.csv` exactly on all learning columns
  (`exploit_steps_mean/std`, `macro_pop_mean`, `numerosity_mean`, `reliable_mean`); only the
  wall-clock columns differ, as expected.
- All 59 workspace tests green, incl. P3 subsumption, P5 expected_case/unexpected_case, GA,
  maze parity, and the three new `m2b_alp_generalization` fixtures (parent-vs-child
  divergence + disabled-u_max inertness locked).

### Per-component memory — unchanged from M2a (no struct changes)

M2b adds no fields to `Classifier<N>`, so the `size_of` decomposition is IDENTICAL to M2a's
table above (Mark dominates, 75%→84% share k=20→135). Runtime peak RSS at each reached k
(ALP-gen reach runs, far below the 5.6 GB cap, confirming TIME- not memory-binding): k=37
0.03–0.06 GB; k=70 0.11–0.14 GB; k=135 0.26–0.38 GB. `Mark` remains the M3 packing target.


---

## Analysis tooling — logs reduce to committed CSVs, figures read only CSVs

Thesis provenance requires every figure to regenerate from the repository alone, but
the raw `mpx_reach` logs are large, arrive in several vintages, and mostly live on the
WCSS cluster. So the pipeline has a deliberate seam:

```
logs (.log/.out) --> tools/parse_mpx_logs.py --> reports/mpx_*.csv --> tools/plot_mpx.py --> reports/figures/
                          stdlib only                committed              matplotlib
```

**Nothing downstream of the CSV reads a log.** The CSVs are small and reviewable, so a
supervisor or examiner can check the numbers behind a figure without cluster access.

### Why `tools/` is a separate uv project from `baseline/`

`baseline/` pins an unmodified pyalcs (Python 3.10, `gym==0.23.0`, `numpy==1.23.5`) and
its lockfile is part of the P8 differential-validation evidence. Plotting dependencies
must not perturb an environment whose job is to stay fixed, so `tools/` carries its own
lock and a much looser Python floor.

### NAMED HAZARD — `seed = base_seed + repeat`

`mpx_reach` runs repeat `r` at `options.seed + r`. An `n_exp=3` log headed `seed=42`
therefore contains seeds **42, 43 and 44**, not three runs of seed 42. Collapsing them
into one series would have hidden the effect that turned out to dominate at k=70 (see
`docs/AGENT_HANDOFF.md` §4a): trials-to-success varies ~2.5x across seeds, and seed 42
is a fast outlier. The parser reconstructs the effective seed for exactly this reason.

Two related log-format facts the parser absorbs: trajectory lines carry no repeat index
(they are attributed to the repeat closed by the next verdict line, and an unclosed tail
becomes the next, unfinished repeat), and older logs predate `u_max` / `alp_gen_variant`
while a single file may hold several runs behind banner lines.

### Chart conventions

No dual-axis plots — the `anatomy` figure is stacked panels sharing one x-axis, because
knowledge, specificity and population have unrelated units and twin axes would invite
reading meaningless crossings. Colour follows the seed rather than its rank, mapped from
every seed in the CSV so that filtering never repaints survivors. A run cut off by its
time cap gets a hollow end marker and an explicit footnote: truncation is a budget
artifact and must never read as a failure to converge.

## ACS2ER — ACS2 with experience replay

Added on `feature/acs2er`. Reference implementation (source of truth):
`pyalcs/lcs/agents/acs2er/` (`ACS2ER.py`, `ReplayMemory.py`,
`ReplayMemorySample.py`, `Configuration.py`). The accompanying MSc thesis
(Ł. Śmierzchała, supervisor O. Unold, PWr 2022, ch. 4–5) motivates the
extension; where the text and the code disagree, the code wins — the
divergences found are listed at the end of this section.

### NAMED HAZARD — ACS2ER deletes current-step learning

**In ACS2ER the learning on the current step is REMOVED. All learning goes
exclusively through replay from the buffer.**

This contradicts the intuition that "ER adds replay *on top of* ordinary
learning", and that intuition produces a wrong implementation. `ACS2ER.py:44-99`
does only `form_match_set` → action selection → `env.step` →
`replay_memory.update(...)` → the replay block. There is **no `apply_alp` /
`apply_reinforcement_learning` / `apply_ga` on the current transition at all.**

Consequences that the implementation must exhibit, and that
`tests/p10_acs2er.rs` pins:

- While the buffer holds fewer than `min_samples` samples the agent **does not
  learn at all** — the population stays empty through the whole warmup window.
- Learning on a sample is **immediate**: match set from `sample.state`, action
  set from `sample.action`, next match set from `sample.next_state`. It is
  **not** deferred by one step the way `Agent::run_explore_trial` defers it.
  The deferred ACS2 loop was deliberately **not** reused or generalised —
  ACS2ER has a different structure and sharing that loop would be wrong.
- The timestamp handed to ALP and GA for every replayed sample is the
  **current** `time + steps`, never the time at which the sample was stored.
- `random.sample(range(0, len(buffer)), er_samples_number)` draws indices
  **without replacement**; `ReplayMemory::sample_indices` reproduces that with
  rejection redraws (the same selection-set strategy CPython uses at these
  `k ≪ n` sizes), not sampling with replacement.
- `_run_trial_exploit` is **identical** to ACS2's — no replay. It is therefore
  shared code, not a copy (see below).

### `LearningAgent` — the agent abstraction

`acs2-core::trial` holds what both agents share: `TrialMetrics`, the
`LearningAgent<N>` trait (`run_explore_trial`, `run_exploit_trial`,
`population()`, `config()`) and the free `run_exploit_trial` function that is
the single implementation of the exploitation loop. `Agent` (ACS2) and
`Acs2ErAgent` both implement the trait and both delegate exploitation to it.

`Agent`'s previous inherent methods were **moved** into its trait impl rather
than kept alongside it. Keeping both would have made every call site silently
resolve to the inherent method (inherent beats trait in method resolution),
so the trait could rot without any call site noticing. Call sites gained a
`use acs2_core::trial::LearningAgent;` import and nothing else; the P9 gate
confirms the move changed no behaviour.

The trait has generic methods (`E`, `S`, `B`), so it is **not object-safe** and
cannot be boxed. This is deliberate: the alloc-free `(&Population<N>,
&[ClassifierRef])` seams are worth more than `dyn` dispatch, and the benches
need static dispatch anyway. Agent choice therefore resolves in a `match` over
`AgentChoice` at construction, with the experiment body written once as a
function generic over `A: LearningAgent<N>`. This composes with the existing
`match size` monomorphisation in `run_reach_dispatch` without multiplying it:
size dispatch stays four arms, and the agent branch lives inside the
per-`N` function.

### ER configuration is a separate type, not new `Configuration` fields

`ReplayConfiguration { buffer_size, min_samples, samples_number }` lives in
`acs2-agents::acs2er::replay`; `Configuration` is **untouched**.

pyalcs models this by inheritance (`acs2er.Configuration` extends
`acs2.Configuration`). The Rust equivalent of that is composition, and it is
also the safer choice here: invariant 1 of this branch is that ACS2 behaviour
stays bit-identical, and a `Configuration` that cannot grow an ER field cannot
leak one into an ACS2 code path. It is Interface Segregation applied literally
— ACS2 does not depend on parameters it never reads. Defaults
(`10000 / 1000 / 3`) match `acs2er/Configuration.py`; the thesis calls the same
three knobs `N`, `N_warmup` and `m`.

### Replay memory

`acs2-agents::acs2er::replay::ReplayMemory<N>` is a `VecDeque<ReplaySample<N>>`
bounded by `max_size`, with
`update` evicting the front (oldest) before pushing, matching
`ReplayMemory.update`'s `pop(0)` exactly. Index `0` is the oldest sample on both
sides, so replayed indices mean the same thing. `ReplaySample<N>` is `Copy`
(`Perception<N>` already is), so replaying a sample does not clone the buffer. The sample
is defined in `acs2-core::learning::replay`, shared with trajectory storage and checkpoints.

All index draws go through the injected `RandomSource` (invariant: no
`thread_rng`, no global state). `sample_indices` clamps the request to the
buffer length instead of panicking; pyalcs would raise `ValueError` there, and
the clamp is unreachable in any configuration with
`min_samples >= samples_number`.

### Cost of the deliberate re-derive

`acs2-core::learning::replay::replay_learning_step` re-derives the next match set with
`form_match_set` after `apply_alp`, exactly as `Agent::run_explore_trial` does,
rather than using the set `apply_alp` maintains in place. The two are provably
equal (`apply_alp` appends every new `p1`-matcher and remaps deletions, and the
input set already held every other matcher), so this costs one extra population
scan per replayed sample and buys consistency with the documented deletion
contract above. Given that ER already performs three `form_match_set` calls per
sample, the deviation was not worth the divergence in style between two agents
that must be read side by side.

### What the differential covers

`baseline/dump_acs2er_differential.py` + `acs2-agents/tests/acs2er_differential.rs`
run the same 60-trial, 886-step explore experiment on both implementations and
compare the final population field for field. Both sources of randomness in the
pyalcs path (the replay index draw, and `PMark.get_differences`' position pick)
are recorded as one chronological event log and served back to Rust through its
`RandomSource`; action selection is scripted on both sides. The test asserts
Rust consumed exactly as many draws, with the same bounds, as pyalcs did —
so a structural divergence fails on the RNG stream even before the population
is compared.

The gate configuration sets `theta_i = 0`. ALP deletion is the only trigger for
the pyalcs mid-iteration skip documented above, and that bug would make an
end-to-end population comparison meaningless. The dumper counts deletions
regardless and the Rust test refuses to compare when the count is non-zero.
ALP deletion itself is covered by the P8 differential, which is unaffected.

`do_ga = false` in the gate, so the GA path through `replay_learning_step`
(including its `sample.done` empty-match-set gating) is **not** differentially
covered — it is transcribed from `ACS2ER.py:83-99` and reviewed, not proven.

### Reference code vs the thesis text

- **§5.3 calls the eviction policy "LIFO"** ("usunięcie najstarszego w buforze
  (ang. Last In First Out, LIFO)"). The prose is right and the label is wrong:
  dropping the oldest entry is FIFO, and `ReplayMemory.update`'s `pop(0)`
  drops the oldest. Implemented as FIFO, per the code.
- **Algorithm 5 shows no `done` handling in the replay block.** The code gates
  both the RL bootstrap (`0 if sample.done else ...get_maximum_fitness()`) and
  the GA match set (`ClassifiersList() if sample.done else er_next_match_set`)
  on the stored `done` flag. Implemented per the code; the algorithm listing is
  incomplete here.
- **§5.3's iteration-count formula, `n * m − N_warmup`,** does not follow from
  the loop. Learning runs on every step from the `N_warmup`-th onward, giving
  `m * (n − N_warmup + 1)` applications. Presentational only — no code depends
  on it.
- `_run_trial_explore` draws `env.action_space.sample()` into `action` before
  the loop and immediately overwrites it. Dead code in pyalcs that consumes a
  draw from the environment's RNG; not reproduced, and irrelevant here because
  the two implementations already draw from different streams (see the P9
  methodology note above).
- `TrialMetrics.reward` is the **total** episode reward in the Rust port and
  the **last** step's reward in pyalcs. This is a pre-existing convention of
  the Rust `Agent`, kept for `Acs2ErAgent` so both agents behind the trait
  report comparable metrics. No benchmark reads it.

## Checkpointing — save and restore of a run in flight

Added on `feature/checkpointing`. The blocker it removes is measured, not argued: one
k=264 seed is 700-4500 CPU-hours against a hard **504 h** per job in the longest queue,
so no single job can finish one. Everything else about it follows from one property.

### The property: a resumed run is identical, not similar

A run saved at trial *n*, exited, and resumed must produce the same trajectory as an
uninterrupted run of the same seed and configuration — trial for trial, not
approximately. `acs2-bench/tests/reach_regressions.rs::a_resumed_run_reproduces_an_uninterrupted_trajectory`
drives three separate processes (whole / first half / resumed half) through the real
`run_reach_repeat`, for **both ACS2 and ACS2ER**, and asserts two things: the
concatenated trajectory lines match the uninterrupted ones, and the checkpoint the
resumed run finally writes is byte-identical to the uninterrupted one's once wall-clock,
RSS and the checksum derived from those fields are removed. All learning fields remain
in the comparison; the resume path verifies integrity separately.

That second assertion is what makes the test hard to pass by accident, but it is not the
whole property: it compares evaluation snapshots, and both arms run the same
implementation. No-flag parity is established separately, by running the pre-change
binary from a git worktree and diffing its output line for line. It was verified
by sabotage: dropping the environment RNG, the agent RNG, the ALP clock,
`trials_since_eval`, the mark, `talp`, `tga`, `tav`, `exp`, population order, the replay
buffer, replay order, replay reward or the replay `done` flag each makes it fail, and so
does serialising floats as six-decimal text instead of bit patterns.

**`ee` round-trips through the codec and is checked there, but no test can cover its
effect on learning.** It is written (`set_mark` clears it) and never read: PEE is not
implemented, and `do_pee` only flips `leave_specialized` in `apply_alp`. It is serialised so
the checkpoint stays complete if PEE lands, not because a trajectory depends on it today.

### What is saved, and why each piece

| Saved | Because |
|---|---|
| Population, in order | `ClassifierRef` is a positional index; reordering it changes deletion and match sets |
| Agent RNG state | every ALP, GA and exploration draw comes from it |
| **Environment RNG state** | `Multiplexer::reset` draws the input bits — a fresh env RNG replays the same inputs from the top |
| `time` (the ALP clock) | `talp` / `tga` are relative to it, so `update_application_average` diverges without it |
| `trials_used` | the x-axis of every archived trajectory |
| `trials_since_eval` | otherwise the resumed run measures at different trial counts and the archive gets an inconsistent series |
| Peak macro population, peak RSS | run-level maxima, meaningless if they restart per job |
| Accumulated wall-clock | elapsed time along the retained checkpoint history; discarded work requires SLURM accounting |
| Replay buffer (ACS2ER) | it *is* the learning input; a fresh buffer relearns from different transitions |

### `ChaChaRandomSource` state — seed, stream, word position

`rand_chacha` 0.3 has no serde in this build and none is added. `ChaCha8Rng` exposes
`get_seed` / `get_stream` / `get_word_pos` and the matching setters, and those three
values determine the generator exactly, including a capture taken mid-block —
`get_word_pos` accounts for the position inside the buffered 4-block window. Both are
pinned in `acs2-core/src/support/rng.rs`.

`RandomSource` gains `capture_state` / `restore_state` with defaults that return
`None` / `false`, so every existing test double compiles unchanged and a source that
cannot be checkpointed fails **loudly** at save time rather than resuming from a
differently-positioned stream. That failure mode — a resumed run drawing from the wrong
place — is the one this design exists to make impossible.

**No container's iteration order became load-bearing.** `Population` is a `Vec` and is
written in order; `Mark` is a `[BTreeSet<Symbol>; N]` and is already sorted; the replay
buffer is a `VecDeque` written front to back. There is no `HashMap` or `HashSet` on the
learning path.

### The file format

Line-oriented text, hand-rolled in `acs2-core/src/checkpoint/codec.rs`. The format
lives beside the shared checkpoint contract. Two choices worth stating:

- **Floats are stored as `to_bits` hex, not decimal.** Rust's shortest-round-trip
  `Display` would also be exact, but exactness by construction is cheaper to review than
  exactness by argument, and a 500-hour run is a bad place to find out.
- **Symbols are two hex digits, wildcard `--`.** 2N characters per condition against a
  printable encoding's N, which at k=264 is ~1.5 KB per classifier and a 12.5 MB file
  for 8,107 classifiers — measured, not estimated. Reviewability wins over size here;
  the disk grant is 200 GB against 27 MB used.

Format 3 adds a required final `sha256 <64 lowercase hex digits>` line. The digest covers
every preceding byte, from the version header through `end\n`. Verification happens before
decoding state. Versions 1 and 2 are refused; there is no implicit unchecked legacy path.
Continue existing version-2 runs with their matching executable, or arrange an explicit
conversion after independently checking the source state.

SHA-256 is supplied by RustCrypto's `sha2` crate in `acs2-core`. One extra linear pass
over the already-rendered bytes is justified for an
artifact representing hundreds of hours: valid-looking changes to an RNG position or a
float previously passed every structural check and silently changed the resumed run.
The file remains inspectable text. This detects accidental corruption; it does not
authenticate the writer or prevent someone recomputing the digest after editing a file.

### What the independent review changed

The change was reviewed by a second model against the acceptance test's blind spots.
Five defects were confirmed against the code and fixed; two challenges to stated
decisions were accepted. The one that mattered:

**A resource cap could swallow an evaluation that was due.** The loop checks the RSS and
wall-clock caps *before* the evaluation block, so a job can stop on the very batch a
measurement was due, leaving the checkpoint owing it. Resuming straight into another
batch shifted that measurement and every later one. Reproduced at k=20 with
`--eval-interval 1000`: evaluations landed at 1500/2500/3500 against 1000/2000/3000, and
**SUCCESS was reported at 66,500 trials instead of 67,000** — the headline metric of the
thesis, moved by a checkpoint. Fixed by paying an owed evaluation before the next batch
(`train_before_measuring`); a fresh run never takes that branch.

The others, in descending order:

- **`--strict-resource-limits` can stop a job between measuring knowledge 1.0 and
  declaring SUCCESS.** Only a stored `SUCCESS` verdict short-circuited a resume, so such
  a run trained on and reported a later success trial. A run is solved at the trial its
  measurement names.
- **Nothing sequences the jobs of a chain.** One checkpoint is one learning state and
  there is no lock; the README had invited submitting a chain in one batch. It now
  prescribes `--dependency=afterany`. A staging file named from the destination plus the
  process id keeps two writers off one another, but that is defence in depth, not a
  substitute for sequencing.
- **`with_extension("partial")` could stage onto the destination itself** when the
  destination already ended in `.partial`, destroying the only recoverable copy, and
  `run.ckpt` and `run.backup` shared one staging file.
- **Booleans were decoded as `text == "1"`,** so anything else read as `false`. A file
  cut immediately after the space before a trailing flag still yields a field — an empty
  one — silently turning a terminal replay sample into a bootstrapped one. Booleans are
  now strict and the file carries an `end` terminator, which also rejects trailing junk.
- **Reopening a closed run inflated its archived cost** with the new process's start-up
  time and footprint.

Two challenges accepted:

- **A changed `--eval-interval` is now refused,** not warned about, unless
  `--checkpoint-allow-eval-change` says otherwise. It does not change what the agent
  learns, only which trials can be observed — which is the number this project reports.
- **The identity now carries the whole `Configuration`** through its `Debug` rendering
  rather than a hand-listed subset of flags. Nothing on the command line reaches `beta`
  or `theta_r`, so a later executable could change one and still satisfy a list; a field
  added later gates resumes without anyone remembering to add it.

One finding was **not** acted on as reported: no ownership lock was added. A stale lock
left by a killed job would block exactly the disaster recovery that
`a_periodic_checkpoint_outlives_a_killed_process` exists to prove works. Job dependencies
sequence the chain; the lock would only convert one failure mode into another.

### Two decisions that are not obvious from the code

**Wall-clock has two readings.** `--time-cap-secs` bounds *this process*, because that
is what the queue kills; the reported and archived `wall=` follows the retained checkpoint
history. Work lost after a save is absent from that number; SLURM accounting measures spend.

**The identity gate excludes the stopping limits.** Seed, encoding, epsilon, `u_max`,
GA, ALP variant and agent settings must match or the resume aborts — resuming under a
different one of those would splice two unrelated runs into one trajectory. Trials, wall
and RSS caps are deliberately absent: a chained run raises them per job, and they change
when a run stops, not what it learns.

`a_periodic_checkpoint_outlives_a_killed_process` covers the disaster path the other
tests miss: every one of them resumes from a *clean* stop, which records a verdict. A
node failure kills a job outright and the last periodic save is all that survives. The
test spawns a real run, waits for a periodic checkpoint, `SIGKILL`s it, and requires the
resumed run to rejoin the uninterrupted trajectory.

### What the second review round changed

The fixes went back to the same reviewer. It confirmed them and found five more, all real,
four of them in the archive stitching that had been written between the two rounds and
reviewed by nobody:

- **Diagnostic rows key `trials` as text and trajectory rows as an int**, so stitching a
  chain with diagnostics from two segments compared `"4000" > 4000` and raised. The
  stitching key is now cast; the stored value is not, because sorting the diagnostics CSV
  by a string is pre-existing behaviour and changing it would reorder the archive.
- **A segment that recorded nothing could not discard the work it superseded.** Boundaries
  were inferred from the rows, so a job that resumed and stopped before its next
  evaluation left the previous job's discarded measurements standing. `parse_log` now
  returns the segments it saw whether or not they produced rows.
- **Segments were ordered by resume point, which is not chronology.** Two jobs resume at
  the same trial when the first dies before saving again, and ties broke lexicographically
  — `_seg10` before `_seg9`, letting the older job overwrite the newer. A restart from
  zero after a deleted checkpoint sorted first and revived history it should have
  replaced. Ordering is now the SLURM job id.
- **A `run-segment:` marker relabelled rows still pending from an earlier block.** Pending
  rows are flushed before the marker takes effect.
- **A SUCCESS could vanish from the archive entirely.** The terminal checkpoint is written
  before the verdict is printed; a job killed between the two recorded no verdict, and
  every later job printed a line the parser did not read as one. A reopening job now
  restates the verdict marked `reopened=true`, and stitching keeps one per run. Confirmed
  by reverting: without it a reopened run prints no verdict line at all.

It also corrected three tests that asserted less than they claimed. The `SIGKILL` test read
the surviving checkpoint position *before* the kill, so a save landing in between made the
comparison wrong; it required no staging file to survive, which a kill during a staged
write legitimately leaves; and it filtered both sides of the comparison above the resume
point, which would have let a resume that restarted from zero pass, since that run
reproduces the same trajectory. The closed-run RSS assertion could pass without the fix
whenever the reopening process happened not to grow, and now forces the saved figure below
anything the process could be using. The staging test checked a filename the writer no
longer produces.

Two more it was right about: the `end` terminator makes the format incompatible, so it is
version 2 rather than version 1; and the process id in the staging name is unique on a
node, not across them, so the README no longer claims two processes never share one.

### What the third review round changed

Two more, both in the archive and both silent:

- **Concatenated segment logs dropped a run without a word.** Boundaries are built once
  per file from the context that survives to EOF, so a file holding two segments emitted
  both under the last one's name and the first's rows found no boundary and vanished.
  Reproduced. Rejected rather than handled: `sync_runs.sh` copies each job's log as its
  own file and nothing produces a concatenated one, so a second `run-segment:` marker or
  a second header block in a checkpointed log now raises.
- **A restart from zero could leave an obsolete SUCCESS standing.** Verdict selection
  only considered segments that recorded a verdict, so a job that restarted the run and
  was killed before printing invalidated the trajectory but not the verdict. The archive
  would have reported success from work the restart replaced. Verdicts now obey the same
  invalidation as measurements.

It also noted that the reopened-verdict test was written in Python against a handwritten
line, so it would have passed if the binary stopped printing one.
`a_reopened_run_restates_its_verdict_on_stdout` runs the real binary through
`CARGO_BIN_EXE_mpx_reach` and pins that it does.

`block` stays in `tools/mpx_selection.py`'s run identity and out of the parser's chained
run key. They are not in conflict: downstream, `block` separates runs *within* one file,
which is what a multi-block non-chained log needs; the parser's key spans files, where a
chained run's segments always carry block 1 — now enforced.

Three rounds, twelve defects, no false positives. Every round after the first found most
of its defects in code written between rounds, which is the argument for reviewing the
fixes and not only the change.

### What a fresh reviewer found

A fifth review, by a model with no history of the previous four, read the whole feature
rather than a diff. It found no missing learning state and no incorrectly restored RNG
position, and five operational or reporting defects. All five were confirmed against the
code; two were reproduced.

- **Trailing arguments overrode the flags the wrapper controls.** Extra arguments are
  appended after the wrapper's own and `mpx_reach` takes the last value of a repeated flag,
  so a trailing `--time-cap-secs` sailed past the allocation check and a trailing
  `--checkpoint-path` defeated the derived path that keeps two jobs off one learning state.
  Reproduced: the guard saw 600,000 and the binary received 1,800,000. Those flags are now
  refused in the tail.
- **An allocation the wrapper could not read silently disabled the time check.** No
  `scontrol` at all means this is not a compute node and skipping is right; `scontrol`
  present and unable to answer is a failure on a node where the check matters, and now
  refuses unless `CHECKPOINT_SKIP_TIME_CHECK=1`.
- **Job ids are not a clock.** SLURM wraps them from `MaxJobId` back to `FirstJobId`, so a
  chain crossing a rollover would order backwards and the older segment would discard the
  newer one's measurements and its SUCCESS. Ordering is now the wrapper's `started=`
  timestamp, with job id and restart count as a tiebreak — and only when *every* segment of
  the run carries one, because ordering a mixed set on it would sort the segments missing it
  ahead of all the others, which is the same silent destruction it exists to prevent.
- **A verdict a later job ran past was still rendered as the run's.** A stopped at 4,000 and
  recorded TIME-LIMITED; B resumed and reached 5,000 with no verdict yet. Stitching kept
  both, and `summarize_mpx.collect()` let the verdict replace the newer point, so the table
  read TIME-LIMITED at 4,000 — a mid-chain reading presented as where the run ended, which
  is the failure §7 of the handoff catalogues four times over. A verdict superseded by later
  progress is now dropped and the run renders as in flight.
- **`wall=` is not the chain's whole compute.** It is the elapsed time along the *retained*
  checkpoint history: work a job did after its last save and then lost to a kill is not in
  it, and `trials_per_s` is correspondingly optimistic. Not fixed, narrowed — see below.

It also corrected a claim in this document: `ee` *is* covered by the codec round-trip test.
What no test can cover is its effect on learning, because nothing reads it.

### Two claims narrowed rather than fixed

**`wall=` is elapsed time along the retained checkpoint history.** Making it the chain's
true expenditure would need per-attempt accounting including work that was discarded, and
the authoritative figure for spend already exists outside the archive: SLURM's own
accounting, which §5 of the handoff uses against the grant. Trials-to-success is the
machine-independent metric this project reports; wall-clock is colour.

**A checkpoint's durability, stated precisely.** The staging file is `sync_all`ed before
publication. The previous primary file is then renamed to `<name>.prev`, and the staging
file is renamed to the primary path. Each rename is atomic, but the pair is not: a process
killed between them leaves the primary absent. `run_reach_protocol` tests only that path's
existence, so it would start fresh on the next invocation. Recovery from `.prev` is manual;
restore it to the primary path before restarting. Directory synchronization is attempted
only for an explicit parent path, and both open and sync failures are ignored. These
existing limitations remain outside the checksum change; this implementation does not
guarantee automatic recovery or directory-entry durability through every node failure.

The version-3 checksum closes the separate content-integrity gap. Truncation, flags,
record counts and trailing records retain their structural checks. Their tests deliberately
recompute the checksum after damaging structure, so a green checksum test cannot hide a
permissive parser. The new corruption test first demonstrates that each changed RNG, clock
or float field parses with a recomputed digest, then requires rejection under its original
digest. The checksum-envelope test covers a missing or altered checksum, extra bytes,
missing final newline and a legacy header.

The checksum and adjusted structural/resume tests were checked with ten individual Rust
mutations: disabled verification, ignored trailing records/counts, omitted agent restore,
skipped owed evaluation, ignored measured success, inflated reopened RSS and suppressed
reopened stdout. Each compiled, selected exactly one test and failed an assertion. The
hard-kill test now parses and verifies the surviving file instead of only checking its
last word. Tests that deliberately alter valid checkpoint fixtures use read/modify/write,
so they still exercise resume behavior rather than failing on stale checksums.

### Budgeting memory for a save

Measured at k=264: a `Classifier<265>` is **7,504 B** resident, of which the mark is 6,360 B
(84.8%), and **1,542 B** as text. `Checkpointed::capture` clones the population and `render`
builds the whole file as a `String`, so a save roughly **doubles the population's footprint**
while it runs:

| population | live | at the moment of a save |
|---|---|---|
| 8,107 (measured at 500 trials) | 0.06 GB | 0.13 GB |
| 100,000 | 0.75 GB | 1.65 GB |
| 300,000 | 2.25 GB | 4.96 GB |

At 500 trials the difference is below the reported resolution — 0.35 GB peak RSS with and
without checkpointing. Budget `--mem` for at least **2.2x the population's resident size**.
If a k=264 population reaches the hundreds of thousands, that is the moment to stream the
render into the staging file and borrow the population instead of cloning it; until then the
simpler code is worth more than the headroom.

**Measured on the first production segment (job 5872532).** The checkpoint at 100,000
trials is **24,905,571 B for 13,394 classifiers — 1,859 B each**, above the 1,542 B measured
at 500 trials because the mark fills as a run proceeds and it is 84.8% of a classifier.
Peak RSS over the same stretch is **397.50 MB** (`sstat -j <id>.batch`). Anchoring the
model to that reading:

```
RSS(pop) ~ 172 MB + pop x 16,867 B        # 7,504 live + 7,504 clone + 1,859 text
```

which puts a population of 300,000 at 5.23 GB and 750,000 at 12.8 GB.

**A save also costs time, and it scales with the population.** Separable from the first
production segment's own log, because only every twentieth interval carries one:

| population | 5,000 trials, no save | with a save | the save |
|---|---|---|---|
| 40-70k | 199 s | 482 s | 284 s |
| 70-95k | 305 s | 711 s | 406 s |
| 95-120k | 411 s | 1,081 s | **670 s** |

That is 5-6 ms per classifier, and it is the clone plus the per-classifier text rendering
rather than the I/O — 209 MB written in 670 s would be 0.3 MB/s, which no disk is. At
`CHECKPOINT_EVERY=100000` and 11.7 trials/s it costs **7.8%** of the run. The lever that
does not touch code is `CHECKPOINT_EVERY`: doubling it halves the overhead and doubles the
work a node fault can take, which at 100,000 trials is about 2.4 h against 500 h segments.

**The binary's own cap is not `--mem`.** `DEFAULT_RSS_CAP_BYTES` is 5.6 GB and the loop
breaks on it with a `MEMORY-LIMITED` verdict, so before `RSS_CAP_GB` existed every cluster
run carried 5.6 GB however much memory it had been allocated — a k=264 population near
300,000 would have stopped a job holding 16 GB. Set the internal cap below `--mem`: SLURM
kills a job that exceeds the allocation and loses everything since the last periodic save,
while the internal cap stops cleanly and writes a checkpoint. At `--mem=16G` and
`RSS_CAP_GB=13` the headroom reaches roughly 750,000 classifiers, above the largest
population this project has recorded (459,284 at k=135, `u_max=16`).

### Budgeting the measurement itself

An evaluation is two sweeps over 50,000 sampled inputs, and they do not cost the same.

`evaluate_knowledge` collects the **reliable** classifiers first and asks each transition
whether any of them anticipates it, so its cost scales with the reliable set, not the
population. At k=264 that set is empty for the whole measured range — every archived
trajectory point reads `reliable=0` — and `.any()` over an empty slice returns immediately.
What remains is building the 100,000 transitions, which is the same work at every call.

`answer_accuracy` forms a match set over the **whole** population for each sampled input.
That is the only `O(population x 50,000)` term in the loop, and at k=264 it is effectively
the entire cost of a measurement.

Both used to hang off `--eval-interval`, so a knowledge grid fine enough to watch a run
climb bought a sweep that does not need to be that dense. `--accuracy-every N` separates
them: knowledge every `--eval-interval` trials, accuracy every `N` of those.

**Measured at k=264, seed 42, `outcome`, `u_max=12`,** on three runs submitted as a
dependency chain so no two shared a node. Same seed means the same population at the same
trial, so the wall-clock difference is the measurement and nothing else. Three
configurations separate the two costs: `t` and `c` pay the same number of sweeps and differ
only in knowledge evaluations, `f` and `t` differ only in sweeps.

| trials | population | knowledge eval | accuracy sweep | ratio |
|---|---|---|---|---|
| 40,000 | 9,520 | 0.43 s | 31.6 s | 74x |
| 80,000 | 12,535 | 0.36 s | 36.6 s | 103x |
| 120,000 | 14,932 | 0.38 s | 42.1 s | 110x |
| 200,000 | 21,800 | 0.23 s | 54.2 s | 237x |
| 240,000 | 22,568 | 0.26 s | 58.9 s | 225x |

**A knowledge evaluation costs about 0.3 s and does not grow with the population**, because
`reliable` is empty and what remains is building the 100,000 transitions. The sweep grows
linearly and is two orders of magnitude dearer.

**The slope from those populations understates it.** Fitting 9.5k-22.6k gives 2.09 ms per
classifier, and the first production segment measures **4.90 ms** — the intervals carrying
a sweep are separable in its own log, because only every twentieth does:

| population | 5,000 trials, no sweep | with a sweep | sweep |
|---|---|---|---|
| 20-40k | 107.6 s | 253.0 s | 145.4 s |
| 40-60k | 184.6 s | 440.3 s | 255.8 s |
| 60-80k | 253.9 s | 594.1 s | 340.2 s |

At 77,607 classifiers a sweep is 380 s against 265 s for 5,000 trials of learning: at
`--accuracy-every 1` the measurement would cost **144%** of the learning, and at 20 it costs
7.2%. Both terms scale with the population, so that ratio is roughly stable as a run grows.
Over the segment's first 1,900,000 trials the thinning is worth **2.22x** — the same
learning would have taken 45.9 h instead of 20.6 h, and after 20.6 h the run would have been
at 1,140,000 trials instead of 1,900,000.

`N=1` is the default and reproduces the previous output exactly — checked against the pre-change binary
at k=20, where every learning column, knowledge value and accuracy value matches line for
line and SUCCESS lands at the same 67,000 trials.

**The cadence is derived, not stored.** The next accuracy trial is recomputed from
`trials_used` as `(trials_used / step + 1) * step`, so the checkpoint gains no field and the
format is unchanged, and a resumed segment lands on the grid an uninterrupted run would have
produced. Carrying a countdown instead would have reset it at the boundary and shifted every
later sweep — the same defect the first review round found on the knowledge grid, where a
resume moved SUCCESS from 67,000 trials to 66,500.

`an_accuracy_cadence_survives_a_resume` pins this. It runs on the k=20 fixture rather than
the k=6 one the other checkpoint tests use, because k=6 reaches knowledge 1.0 on its second
measurement and ends the run before a break can sit between two sweeps. It was verified by
sabotage: resetting the threshold on resume, advancing it by the evaluation interval instead
of the step, and dropping the `+1` are each caught, the first as an extra sweep the
uninterrupted run does not have.

A caveat the flag does not remove: nothing gates `--log-accuracy` or `--accuracy-every`
across a resume the way `--eval-interval` is gated. Changing either mid-chain thins or
thickens the accuracy grid of a single run without complaint.

### What the fresh reviewer's second pass changed

Its verification round confirmed the flag-override and stale-verdict fixes and found four
more, two of them in the fix for its own finding:

- **`started` was compared as text.** `date -Is` writes local time with an offset, so across
  a daylight-saving change the later job carries the smaller string —
  `02:30:00+02:00` sorts after `02:00:00+01:00` although the second is half an hour later.
  Poland changes clocks on 2026-10-25 and the grant runs into 2027, so a k=264 chain reaches
  it. Ordering now compares parsed instants, and a `started` that cannot be parsed no longer
  counts as a clock.
- **One missing `started` reinstated the wrapped-job-id bug.** The all-or-nothing fallback
  meant a single segment without a timestamp threw the whole run back onto ids. Guessing an
  order has now produced silent loss twice, so an unorderable chained run **raises** instead:
  ordering decides which segment's measurements survive and is not inferred.
- **A missing `scontrol` still disabled the time check inside an allocation.** "No scontrol
  means this is not a compute node" is not true — a module environment can strip it. Every
  way of failing to establish the limit now takes the same explicit override.
- **The durability claim, again** — see above.

It also noted a comment in `mpx_reach.rs` still saying "the whole chain's compute" after the
docs had been narrowed, and that a test which used to pin the numeric fallback had stopped
doing so once the fixture gained timestamps. Both fixed.

### Clock order needs supporting evidence (2026-09-11)

`boundaries_by_run` still uses parsed instants to propose chronology, but no longer accepts
that proposal without checking the chain. Its first segment must start at zero; callers
must provide the initial log, not a suffix of the chain. Each later resume point must be
at or below the preceding segment's furthest recorded progress. Progress includes trajectory,
accuracy, coverage, diagnostic and verdict trials, and the segment's own resume point.
The latter lets an attempt that printed nothing new hand the same checkpoint onwards.
Restarts at zero remain valid and invalidate the history they replace.

The largest logged trial is a **lower bound**, not an upper bound. Periodic saves can land
between evaluations, and a killed process prints no terminal verdict. A link beyond the
recorded bound is therefore refused as *unsupported*, with a message naming both logs and
trial counts; it is not proof that the clocks are wrong. This deliberately rejects some
valid sparse chains rather than deleting measurements under an unverified order. Recover
missing logs or independently verify their chronology and progress before repairing an
archive input; do not fabricate an evaluation row to satisfy the check.

Timezone-free timestamps are refused rather than interpreted in the parser machine's
timezone. Equal instants can be resolved only by distinct numeric restart counts of the
same SLURM job. Job ids and filenames cannot break a tie across jobs. A job's attempt
counts must increase in clock order, including when its instants differ. Validation also
runs when every segment is empty, before any CSV is written.

These checks detect contradictions and unresolved timestamp ties, not arbitrary clock
skew: two attempts resuming from the same point can interlock in either order, and distinct
but wrong timestamps are not distinguishable from correct ones using the current logs.
Synchronized clocks remain an operational requirement. Removing that assumption requires
explicit predecessor identities in future checkpoint/log records, not sorting by trial
counts. The retry regression is renamed `test_clock_order_wins_when_retries_share_a_resume_point`;
it pins replacement of a larger discarded trial count and catches filename ordering.

The wrapper now checks `scontrol`'s exit status before parsing its output. Previously a
failed query could print `TimeLimit=UNLIMITED` and still bypass the guard. Its regression
checks both empty and plausible output with exit status 1, preservation of an existing log,
and the explicit override. Nine affected Python tests were individually run with their
protection removed; each selected exactly one test and failed an assertion, rather than
failing to import the test module.

### Verifying the reviewer's own implementation

The reviewer that found the last nine defects was handed the remaining open items to
implement rather than report — it has repository access, and the earlier insistence on
read-only was my constraint, not its limitation. Its two commits were verified here rather
than accepted: all four gates re-run independently (101 Rust tests, 45 Python tests, P9
byte-identical, the archive unchanged), every check it added sabotaged one at a time under a
harness that asserts the test *ran*, and the twelve-segment chain re-measured end to end.
Everything it claimed holds.

Two things the verification added.

**The new dependency had to be checked against the target that matters.** The checksum
originally brought `sha2` and its tree into `acs2-bench`; the dependency now follows the
unchanged codec into `acs2-core`. The cluster binary is built `--target x86_64-unknown-linux-musl`, and nothing had
compiled that tree for musl. `cargo check --target x86_64-unknown-linux-musl` passes, which
covers compilation but not linking; the cluster remains where the real build happens.

**A loud refusal must not silence the sync.** The parser now refuses a chain whose ordering
it cannot support, which is right on its own — but `tools/sync_runs.sh` runs the parser
under `set -e` *before* it commits, so a refusal would abort with a freshly pulled log
sitting uncommitted, in exactly the one-copy state that script exists to end. That is this
repository's other named failure, traded against the first. The rebuild is now fenced: if
the parser refuses, the logs are committed with a message saying the archive was not rebuilt,
and the refusal is reported afterwards. The irreplaceable half is never held hostage to the
derived half.

### The sabotage harness was broken, and what that cost

Every fix in this feature was checked by reverting it and requiring a test to fail. On the
Rust side that worked: re-run with an explicit check for "compiled but failed" rather than
just "did not print `1 passed`", all eight core sabotages genuinely compile and genuinely
fail.

**The Python harness did not.** It invoked
`python -m unittest tools.test_mpx_archive.ArchiveTests.<name>`, which cannot import
`parse_mpx_logs` — `tools/` is only on the path under `unittest discover`. Every such run
errored before reaching a test, and the harness read any non-`OK` result as a catch. Every
Python-side sabotage reported during this work proved nothing.

Re-run correctly with `unittest discover -s tools -p 'test_*.py' -k <name>`, and requiring
that a test actually ran, all of them hold except one, which was a real gap:

**`test_work_a_killed_job_did_after_its_last_checkpoint_is_superseded` did not test
superseding.** Its resumed segment re-measured every trial the killed one had, so
overwriting by trial gave the same answer as discarding and re-inserting. The drop only
matters when the resumed job does *not* reach a trial again — it stops earlier — and then a
measurement of discarded work survives. The fixture now has the resumed job stop at 7,000
after the killed one recorded 8,000, and keeps the overwrite case alongside it.

One sabotage that "still passed" is not a gap: choosing the verdict by maximum trial count
*after* invalidation is provably the same as choosing the last chronologically, because a
job cannot end with fewer trials than it resumed at. Selection by maximum taken independent
of the boundaries is caught.

The lesson is narrow and worth keeping: a sabotage harness must assert that the test **ran**,
not merely that the command failed.

### What the fourth review round changed

Nothing in the diff it was given — the round-3 fixes hold. It found one defect anyway, in
the wrapper, by following a question the brief asked it to consider.

**SLURM requeues a job under the same id**, which is exactly the case checkpointing exists
for: node failure, preemption. The log name carried only the job id and the wrapper
truncates it, so the second attempt erased the first's. Measured: three attempts under one
job id left a single log with one measurement at 6,000 trials, the first 4,000 trials of
trajectory gone — while the run itself continued correctly from its checkpoint. Neither
rejection fires, because the surviving file is a perfectly well-formed single segment. The
name now carries `SLURM_RESTART_COUNT` and the provenance line carries `attempt=`, which
also orders the attempts of one job within `segment_order`.

This is the archive failure this repository keeps having: the run is fine, the record is
not, and nothing says so.

It also pointed out that the second-marker guard was never pinned on its own — both
concatenation fixtures carry two headers, so they would still raise through the header
check with the marker guard removed. My sabotage of that guard had "passed" for that
reason. Pinned now with two markers and one header.

### How the archive reads a chained run

A checkpointed run spans several jobs and `slurm/mpx_reach.sh` gives each its own log
(`..._seg<jobid>.out`) — a single filename would leave only the last segment, and the
segments are where the trajectory lives. Downstream tools key a run on `source`, so
without help a chain reads as **independent runs sharing a seed**, which is what
`plot_mpx.py` was hardened to refuse. Measured on a three-segment k=20 chain before the
fix: two verdict rows for one run.

The wrapper emits the provenance and `tools/parse_mpx_logs.py` acts on it:

```
run-segment: base=<stable run name> checkpoint=<path> checkpoint_every=<n> resumed=yes|no
```

- **`source` becomes the run, `segment` the job.** A new `segment` column carries the file
  a row came from; it is empty for every log written before checkpointing, and the rebuilt
  archive is unchanged apart from that empty column — 79 verdict, 68,730 trajectory and
  63,471 diagnostic rows, none differing on any existing field.
- **A later segment supersedes an earlier one above the trial it resumed at.** A resumed
  job re-runs whatever the previous one did after its last checkpoint, so the same trial
  can appear twice with different values and the earlier one is of work that was
  discarded. Verified against a real `SIGKILL`: a job logged measurements at 6,000 and
  8,000 trials but checkpointed at 4,000, and the stitched series reproduces an
  uninterrupted run's values exactly.
- **One verdict per run, not one per job.** Intermediate jobs stop on their own wall clock
  and record TIME-LIMITED; that says a job stopped, not that the run did. The run's verdict
  is the closing segment's — last in validated clock order, not by trial count, because a job
  killed after its final checkpoint can report more trials than the job that legitimately
  superseded it.

Superseding is applied once per segment, not once per record. Doing it per record makes
each of a segment's own rows discard the one before it, which is a mistake that reads as
correct and was caught only by running a real chain through the parser.

`--eval-interval` must stay constant across a chain — `mpx_reach` refuses a resume that
changes it without `--checkpoint-allow-eval-change` — or the stitched series carries two
sampling rates and trials-to-success stops meaning anything.

## Compact multiplexer learning and rule census

The separate [mpx_census binary](../acs2-bench/src/bin/mpx_census/main.rs)
implements single-step ACS2 for MPX with the pyalcs variant. The ordinary agents
still use the original classifier slice. A slot in the packed store holds the
condition mask, its values and a mark mask per input symbol. Validation has its
own position and its initial value is fixed by the encoding. Each literal indexes
a rejection bitset over slots. Reusing slots and occasionally compacting the store
preserve learning order because the agent sorts matches by proposal ID. In-place
parent generalization updates the index. The sampled evaluator transposes the
same 50,000 inputs, preserving both the ordered tie candidates and the private
selection stream. External IDs track both parents of a crossover, filtered proposals,
absorption targets, edits and deaths. Checkpoints use the original codec in chunks.
A checkpoint alone lacks birth origins and ancestry.

### Resume and archive controls

The [study](../experiments/multiplexer-rule-census/README.md) measured commit
`ced39f1` on Lem, using musl. On a single AMD EPYC 9554 node we ran the pinned
`mpx_reach_9c737da` and the packed binary sequentially. Both 20,000-trial comparisons
verified the seals and matched the rendered bytes after excluding only peak RSS,
wall and checksum. This includes every mark, population order, RNG state and clock.
The timings include loading and saving. The reference process was stopped at its
first completed save. RSS denotes process peak, independent of the inherited peak
recorded in the checkpoint.

| k | Start trial | Rules | Reference / compact s | Speedup | Reference / compact MB |
|---|---:|---:|---:|---:|---:|
| 264 | 103,370,000 | 134,506 | 1121.14 / 10.84 | 103.4× | 3497.6 / 63.1 |
| 135 | 1,500,000 | 72,515 | 492.93 / 3.19 | 154.6× | 979.1 / 27.0 |

The second starting state comes from outcome seed 42. The archived runs retained
logs only. All 15 specified end trials and final reliable counts matched, as did
population size, reliable count and knowledge at the printed precision on 5,553
trajectory points at 70 and 135. The three 37-bit log entries have no explicit
grid. Their repeats used 6,000. Differential tests also exercise both encodings
with active measurements and compressed histories against the ordinary agent.

### Timing of enrichment and sampled success

Each macro contributes once. E divides total specified address bits by total
input specificity times a/k. Historical diag population specificity includes the
validation symbol. This census excludes it and measures it separately. The exact
rule accuracy averages over compatible addresses, counting a specified contradiction
as zero and unknown data as one half. T2 and T99 date the first of three consecutive
observations with E ≥ 2 and sampled greedy accuracy ≥ .99 respectively. TK dates
the first sample with knowledge 1. The clocks use different grids and reflect
observations, with no interpolation. Outcome is diagnostic. Only flip supports
comparison with conventional MPX.

All 44 runs reached TK. The table gives medians in millions of trials. Pair counts
compare T2 with the indicated clock within each group. They give concordant,
reversed and tied pairs, counting any tie once.

| k | Encoding | Seeds | T2 | T99 | TK | TK range | vs T99 | vs TK |
|---|---|---|---:|---:|---:|---|---|---|
| 37 | flip | 42–51 | .174 | .570 | .912 | .678–1.116 | 36/4/5 | 29/14/2 |
| 37 | outcome | 42–51 | .060 | .261 | .558 | .384–.732 | 17/13/15 | 17/15/13 |
| 70 | flip | 42–51 | 1.17 | 17.25 | 22.23 | 14.04–66.42 | 19/23/3 | 22/20/3 |
| 70 | outcome | 42–51 | .300 | 2.67 | 5.16 | 4.02–62.34 | 17/23/5 | 19/22/4 |
| 135 | outcome | 42,43,45,46 | 2.22 | 15.12 | 45.00 | 30.24–55.56 | 0/5/1 | 3/2/1 |

Among T2, the post-trial population peak, 50 simultaneously reliable rules,
accuracy above .55 and positive knowledge, the first observed event differed
by group. At 37 flip the peak came first six times and accuracy three times,
with one accuracy/knowledge tie. At 37 outcome accuracy came first nine times
with one such tie. At 70 flip knowledge was first eight times and the peak twice.
Knowledge was first in every 70 and 135 outcome run. For 135, 50 reliable rules
preceded T2 only for seed 42. Dropping extra checkpoint-only points at 70 changes
one T2, outcome seed 43 from .25 M to .27 M. It turns one reversed pair into a tie
against each clock.

Here positive knowledge means the first nonzero sample, just .0002–.0008
and 1–4 reliable rules at 135. All eight peak-first flip runs peaked at
trials 306–445 (37 seeds 45, 46, 48–51 and 70 seeds 44, 48).
A post hoc check uses W, the first of three consecutive samples with
knowledge ≥ .01, and S, the peak after excluding the first 10,000 trials.

| Size and encoding | Observed order (counts) |
|---|---|
| 37 flip | W → T2 → S (7), W → S → T2 (3, seeds 44, 45, 48) |
| 37 outcome | W → S → T2 (10) |
| 70 flip | W → T2 → S (10) |
| 70 outcome | W → S → T2 (9), S → W → T2 (1, seed 42) |
| 135 outcome | W = T2 → S (3), T2 → W → S (seed 46, 2.00 vs 2.16 M) |

Across all three intervals split at T2 and T99, expected-case proposals were
the most frequent origin in each run. Action-set deletion accounted for over
99.99% of macro deaths in each interval. At 135 the median across seeds of mean
applications at death was 3.00, 3.00 and 2.92 in order. The first three-point
stretch of quality versus exact accuracy with Pearson r ≥ .2 began at .84–1.32 M
there. This threshold is descriptive. Among seeds 42–44 the median longest path
from covering to the first 50 distinct reliable IDs was 13 generations in each
37-bit encoding, 33 at 70 flip and 49 at 70 outcome. The history includes address
losses on the surviving parent, even when the child retained those bits.

### Strict coverage at saved populations

A cover must agree on action and effect and have a strict subset of the literals
including validation. At 70 flip seed 43, 2 M trials, covers with experience above
20 reached 1,137 of 3,394 rules (33.50%). One marked rule specifying only validation
covered 1,132 of them. The 1,137 rules averaged 1.415 address bits and .538 exact
accuracy. Requiring unmarked covers left zero at that point. The largest shares
with experience above 20 were 2.01% for 70 outcome and 1.71% for 135 outcome.
Through 3 M the maximum at 135 was .32%. Requiring unmarked covers kept every
saved 70 and 135 share below .72%. These statements concern saved points alone.

For the 264-bit snapshots at 80,618,000 and 103,370,000 trials the respective
E values were 1.0334 and 1.0363, with correlations .0861 and .0880. Strict coverage
counts were 15,562 and 15,815, then 92 and 153 with experience above 20, and zero
in both stricter tiers. Neither reading establishes a limit on future learning.
The study charged 2.117222 CPU-hours for the registered runs. Verification and
gates are accounted separately. The branch does not install this binary for the chain.

## Attribute weights in multiplexer learning

The [study](../experiments/multiplexer-attribute-weights/README.md) isolates
four interventions in `mpx_census`. The two action-specific pair matrices see
only random-branch trials. They use signed input pairs, a constant validation
column and the sign of the observed validation symbol after the action.
A refresh includes both partial batches. Only inputs receive weights. Address
indices and their count are used for diagnostics outside the learner.
The environment uses the address to compute the correct response.
`choice` weights one expected-case draw. `full` also weights removals, reduces
mutation of high-scoring inputs and includes selected inputs at covering.
The quota control credits marked hits and delays ALP proposals until four
own errors. The archive prefix prevents resumption without the extra state.

The 1,026 pilot runs used seeds from 42–51. Exploratory results on 901–904
were known when the thresholds were set. The choices, executable digest and
800 registered runs were fixed in `f3d51f3` before using seeds 100–129.
TK, T99 and W use a fixed sample of 50,000 inputs. TK is the first point
with knowledge 1. T99 and W date the first of three consecutive points with
greedy accuracy at least .99 and knowledge at least .01 respectively.
Censoring ranks above events. Only flip supports conventional MPX comparisons.
E is descriptive because the intervention itself changes address enrichment.

The environment and agent use separate ChaCha8 objects initialized with
the same seed on stream zero, including in plain arms and older programs.
Their draws cannot be assumed independent. With ε=1 the first action
equalled input bit 0 for all 100,000 seeds checked. In 37-bit flip choice
on seeds 100–129 the agreement was 30/30 on trial 1, 1,493/2,970 on trials
2–100 and 148,406/297,000 on trials 101–10,000. Bit 0 is observable. These
counts do not establish leakage of the correct response or quantify an
effect on the criteria. The streams were left unchanged.

### Registered results

All four criteria held. The table gives medians for full in flip. Trial
counts are in millions. CPU seconds exclude evaluation. The rank clock dates
the first of three refreshes with all address inputs ranked first.

| Bits | u_max | TK events | Rank | T99 | TK | TK range | CPU s | Final rules |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 37 | 6 | 30/30 | .003 | .012 | .0345 | .027–.063 | .17 | 349 |
| 70 | 7 | 30/30 | .007 | .030 | .110 | .080–.200 | .61 | 623.5 |
| 135 | 9 | 30/30 | .019 | .080 | .420 | .320–.500 | 3.12 | 1,116.5 |
| 264 | 10 | 30/30 | .049 | .250 | 1.950 | 1.450–2.800 | 24.89 | 2,099 |
| 521 | 11 | 5/5 | .133 | .800 | 8.500 | 7.500–9.800 | 249.98 | 4,060 |
| 1034 | 12 | 5/5 | .413 | 2.250 | 33.750 | 26.250–35.500 | 4,090.28 | 8,115 |

- C1. Tuned plain median TK was 8.30 M at 70 (30 seeds) and 111.15 M at
  135 (10 seeds). Dividing by the full medians gives 75.45 and 264.64.
- C2. All 30 full flip runs at 264 reached TK by 2.8 M, enabling both
  larger sizes on seeds 100–104.
- C3. At 264 and u_max 12, choice reached T99 in all 30 seeds per encoding
  by 20 M. The medians were 2.10 M in flip and .95 M in outcome. TK occurred
  in 0/30 and 30/30 respectively. No plain control reached W within its
  original observation window. Twelve ran to 30 M and one continued
  from 103.37 M on its own 5,000-trial grid.
  Its allocation expired after the point at 293.505 M, with 144,069 rules.
  Peak sampled knowledge in this interval was .00011. Only this run lacks
  a final archive. At 264 the four quota runs had no W by 30 M. The four
  shuffled-choice runs had no W by 20 M. The driver assigned the weighted
  cap of 20 M instead of the planned 30 M because choice was enabled.
  These four controls enter no criterion and were left as observed. An audit
  of all 1,836 original allocations found no other configured cap mismatch.
  In outcome at u=13, seed 42 had positive knowledge at all 74 observations
  from 26.35 to 30 M, ending at .00064. E rose from 1.072 at 26 M to 1.218
  at 30 M. Of 11 reliable rules, five were incorrect on some compatible
  inputs. The W threshold therefore misses an early change in this run.
  Extending four outcome controls gave three W events and one T99. This
  refutes the claim that blind attribute choice prevents learning beyond
  135 bits in outcome. Plain learning was much slower in these observations.
  Weighting one repeatedly used draw was sufficient for T99 at 264 in both
  encodings. C3 compares different thresholds, seeds and observation windows.
  It does not identify a unique or primary obstacle. In the 135-bit flip
  ablation at u=9, cut + mutation + covering reached median T99 in .10 M
  without weighted choice, versus .53 M for choice alone. This ablation
  used the full pilot's u, whereas registered choice at 135 used u=11.
- C4. At 135 on seeds 42–51 the full pilot median T99 was .08 M in flip and .16 M
  in outcome. All ten shuffled runs per encoding were censored at 50 M,
  giving lower bounds of 625 and 312.5 on the median ratios.

### Additional flip seeds after observing the registered results

After seeing the first five results at each size, five more seeds (105–109)
were run per size with the same executable, settings and caps. These
observations are excluded from the registered list and criteria.

| Bits | TK events | Median T99 (M) | Median TK (M) | TK range (M) | Median CPU s | Median final rules |
|---:|---:|---:|---:|---|---:|---:|
| 521 | 5/5 | .70 | 8.30 | 7.30–10.00 | 281.36 | 4,057 |
| 1034 | 5/5 | 2.25 | 34.00 | 27.00–41.25 | 4,156.06 | 8,012 |

On a second 50,000-input sample per size (seed 2736789654), all 70
registered and 10 additional full populations at 264 and above covered both
actions everywhere and no reliable rule made an error. For choice at 264,
16 flip and 26 outcome populations contained reliable rules that were wrong
on at least one fresh input. Knowledge counts coverage by a correct reliable
rule even if another reliable rule disagrees. The two samples provide no
exhaustive coverage guarantee.

SLURM charged 149.658333 CPU-hours before the additional seeds and 6.150556
for the additional runs. This includes all experiment attempts. Gates and
checks are separate.

### Plain ACS2 beyond the initial tuning range

The [follow-up](../experiments/multiplexer-attribute-weights/plain_limits.md)
added 28 runs after the original results were known. The executable was
unchanged. These observations leave the choices, registration and C1–C4
unchanged. At 264 bits the four outcome runs resumed from their 30 M states
with ε=.8. The next observation was at 30.05 M in each. Flip ran from zero
with ε=1. Times below are cumulative millions of trials. A dash means the
event was absent through the last observation. None of these eight reached TK.

| Encoding | u_max | Seed | W | T99 | Stop | Last observation | Knowledge | E |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| outcome | 13 | 42 | 45.70 | 284.90 | 300 | 300 | .74241 | 6.048 |
| outcome | 13 | 43 | — | — | 220.160 | 220.15 | 0 | 1.070 |
| outcome | 14 | 42 | 56.30 | — | 102.400 | 102.40 | .47056 | 4.747 |
| outcome | 14 | 43 | 54.40 | — | 109.579 | 109.55 | .68903 | 4.868 |
| flip | 13 | 42 | — | — | 300 | 300 | 0 | 1.030 |
| flip | 13 | 43 | — | — | 300 | 300 | 0 | .944 |
| flip | 14 | 42 | — | — | 300 | 300 | 0 | 1.049 |
| flip | 14 | 43 | — | — | 300 | 300 | 0 | 1.012 |

Plain ACS2 can start at 264 bits in outcome with a looser u_max. The
original 30 M window ended before all three observed starts. Both u=14
runs still gained knowledge and E in their final 10 M before the CPU cap.
Knowledge rose from .42877 to .47056 and .64125 to .68903 respectively.
At u=13 seed 42 gained slightly (.74085 to .74241) while E fluctuated near
6. Seed 43 had zero knowledge throughout its last 10 M, with E near 1.08.
In flip there were three isolated positive knowledge readings. At u=13
seed 43 had .00004 at 74.75 M. At u=14 seed 42 had .00430 at 82.35 M
and .00004 at 227.60 M. Each returned to zero at the next observation.
All four runs had zero knowledge over the final 10 M. E fluctuated
near 1, with no consistent rise across endpoints and 5 M window medians.

For flip at smaller sizes, each comparison uses the same pilot seeds
within a size. Ratios divide each median in millions of trials by the
corresponding full median. All plain settings below use ε=1.

| Bits | Seeds | Setting | TK events | TK | T99 | TK / full | T99 / full |
|---:|---|---|---:|---:|---:|---:|---:|
| 135 | 42–46 | full | 5/5 | .400 | .080 | 1 | 1 |
| 135 | 42–46 | chosen u=13, β=.05 | 5/5 | 125.9 | 110.2 | 314.75 | 1377.5 |
| 135 | 42–46 | u=14, β=.05 | 5/5 | 148.2 | 119.5 | 370.5 | 1493.75 |
| 135 | 42–46 | u=13, β=.1 | 3/5 | 424.9 | 316.3 | 1062.25 | 3953.75 |
| 70 | 42–51 | full | 10/10 | .110 | .030 | 1 | 1 |
| 70 | 42–51 | chosen u=8, β=.05 | 10/10 | 8.600 | 7.350 | 78.18 | 245 |
| 70 | 42–51 | u=8, β=.1 | 10/10 | 7.775 | 6.750 | 70.68 | 225 |

At 135 neither alternative improved the chosen setting. Two runs at β=.1
were censored for TK at 500 M. At 70 the registered plain comparator was
suboptimal on these pilot seeds. Increasing β to .1 reduced median TK by
9.59% and T99 by 8.16%. The alternative has no registered-seed comparison.

The extension used 82.785556 CPU-hours across 23 completed tasks. All 28
final populations were saved. Experiment usage through this extension was 858,940 CPU-seconds
(238.594444 hours).

## Goal port

Added on `feature/trajectory-utility`. HER, trajectory utility and every agent compared with
them need what `Environment<N>` does not have: a goal, and the reward and termination of a
stored transition recomputed for a goal the transition was not collected under.
`acs2_core::ports::goal` supplies that as a second port. It is additive — `Environment<N>`,
`StepOutcome`, `Info`, `Configuration`, `Classifier` and the checkpoint codec are unchanged,
and the maze and multiplexer paths do not see it.

### Core module groups and agent ownership

Core source is grouped by role; paths in this table are relative to `acs2-core/src/`:

| Group | Modules |
|---|---|
| `representation/` | `symbol.rs`, `perception.rs`, `condition.rs`, `effect.rs`, `mark.rs`, `classifier.rs`, `population.rs`. |
| `learning/` | `alp.rs`, `ga.rs`, `rl.rs`, `subsumption.rs`, `action_selection.rs`, `replay.rs` (`ReplaySample` and the shared full replay learning step). |
| `ports/` | `environment.rs`, `goal.rs`. |
| `support/` | `config.rs`, `rng.rs`, `knowledge.rs`, `measurement.rs`. |
| `trial.rs` | `LearningAgent`, `TrialMetrics`, `TruncationMode` and the shared exploitation trial. |
| `checkpoint.rs`, `checkpoint/codec.rs` | Agent checkpoint contract/state and the unchanged format-3 codec. |

Each group exposes its defining modules through `mod.rs`; `lib.rs` declares the groups,
trial and checkpoint modules. There are no former-path re-exports or facade modules.
All callers, including `mpx_reach.rs`, P9, measurement, tests and examples, import the
defining paths. Source locations and declarations change; learning, parameters,
defaults, checkpoint identities and serialized bytes do not.

Every learning agent belongs to `acs2-agents`, one module directory per family:
`acs2/`, `acs2er/` (FIFO replay memory and `ReplayConfiguration` in `replay.rs`, diagnostic
one-update variant in `one_update.rs`, episodic variant in `episodic.rs`) and `acs2her/`.
Their shared episodic collection and
copy-update dispatch live in `episodic_replay.rs`. The full replay step stays in core
because ACS2ER and episodic/HER learners use it; `ReplaySample` stays there because
trajectory relabeling and checkpoint storage also use it. Agent parameters stay in their
family. Agent-dependent test suites live in `acs2-agents`, with environment construction
as a development dependency; core and environments have no dependency on agents.

The running MPX chain builds from `feature/mpx264` in its own clone and does not merge
these changes during the chain. Its code has not changed since that branch split from
`main`, so this branch can use the clean layout without preserving its former imports.

### Agent run names (2026-10-14)

Every agent type is named `Agent` in its defining module. Callers using several agents
qualify those modules or alias imports, for example `acs2er::Agent as Acs2ErAgent`.
ACS2ER owns both replay schedules and the one-update variant; episodic replay without
goal substitution is a variant of ACS2ER. ACS2HER owns its named hindsight presets
and the test-only `pyalcs_differential.rs` oracle.

| Archived run name | Current run name | Module in `acs2_agents` | Type |
|---|---|---|---|
| `acs2` | `acs2` | `acs2` | `Agent` |
| `acs2er` | `acs2er` | `acs2er` | `Agent` |
| `acs2er_u1` | `acs2er_one_update` | `acs2er::one_update` | `Agent` |
| `er_episodic` | `acs2er_episodic` | `acs2er::episodic` | `Agent` |
| `her_full` | `acs2her` | `acs2her` | `Agent`, preset `Acs2Her` |
| `her_values` | `acs2her_values` | `acs2her` | `Agent`, preset `Acs2HerValues` |
| `her_values_shortened` | `acs2her_values_shortened` | `acs2her` | `Agent`, preset `Acs2HerValuesShortened` |

The executable accepts and writes current names only. An archived CLI name is refused
with its replacement. The sole machine-readable mapping is
[`experiments/grid/agent_names.json`](../experiments/grid/agent_names.json).
`acs2-measure::agent_names` embeds those bytes for the pinned fixture readers and CLI
diagnostics. The adjacent Python module supplies the shared collector, replay-rule
validator, duplicate/pilot learning-field reader and cross-version identity comparator.
Readers normalize a copy of the `agent` field and resolve per-agent settings under
either spelling; raw rows, manifests and their checksums remain unchanged.

New comparisons with archived rows use `grid_identity.compare`, which compares binary64
bits after excluding the existing provenance/timing fields and the analysis-only `arm`.
The registered phase-5 code, plan, fixtures and rows retain archived names and use their
pinned binaries. Its analysis label `her_values_p2of3` remains unchanged and is absent
from the run-name mapping. The agent and arm names in the implementation/results
sections below use current names, except that closed analysis label.

### Commit-history labels

These labels occur in older thesis-line commit messages. History is not rewritten;
the sections below are named by their implementation or measurement:

| Historical commit label | Section |
|---|---|
| phase 1 | [Goal port](#goal-port). |
| phase 2 | [Goal environments and geometry provenance](#goal-environments-and-geometry-provenance), including the environment interface and random-policy sparsity. |
| phase 2b | [Learning at an episode boundary](#learning-at-an-episode-boundary). |
| phase 3a | [Goal measurement layer](#goal-measurement-layer). |
| phase 3b | [Pilot grid: ACS2 and ACS2ER on ten goal configurations](#pilot-grid-acs2-and-acs2er-on-ten-goal-configurations). |
| phase 4 | [Trajectory storage and relabeling](#trajectory-storage-and-relabeling). |
| phase 5 | [Hindsight copy updates and held-pair replay results](#hindsight-copy-updates-and-held-pair-replay-results). |

### Checkpoint and multiplexer compatibility

The checkpoint identity renders the whole `Configuration` through `Debug`
(`checkpoint_identity` in `mpx_reach.rs`), and a resume asserts that identity. A new
`Configuration` field therefore stops every checkpointed chain on its next segment once the
cluster binary is rebuilt, and the reader accepts format 3 only. Parameters of goal agents
live in their own types, as `ReplayConfiguration` does for ACS2ER, and the goal line runs
through its own binaries rather than `mpx_reach`, whose source `acs2-bench/tests/reach_regressions.rs`
includes verbatim.

`Configuration`'s derived `Debug` contains its bare type name, without a module path.
Grouping the source therefore leaves that identity string unchanged; neither
`type_name` nor `module_path!` is introduced into identity or checkpoint handling.

### Reward and termination are derived, not reported

A goal environment reports what it cannot avoid knowing — the observation, the goal the step
**achieved**, whether the new state ends the episode under every goal (`terminal_state`),
and whether the time limit was hit (`time_limit_reached`). `GoalStep::outcome(objective,
desired)` derives the rest:

- `reward = objective.reward(achieved, desired)`
- `terminated = terminal_state || objective.is_reached(achieved, desired)`
- `truncated = !terminated && time_limit_reached`

The last rule is the gym `TimeLimit` exclusivity that `Maze::step` already follows: a goal
reached on the limit terminates. Because the environment never states a reward, relabeling a
transition with another goal cannot disagree with what the environment would have said.
pyalcs is the counterexample: its three ACS2HER variants relabel with 1/0, 0/−1 and a
user function, none on the environment's 1000/0 scale, and mark every relabeled sample
`done=False` even when it reaches its goal. The price is a restriction: a goal task's reward
must be a pure function of (achieved, desired).

**NAMED HAZARD — goal rewards must be non-negative.** `Population::get_maximum_fitness`
folds from `0.0`, so a bootstrap over classifiers with negative fitness is clipped to zero.
The 0/−1 scheme of the HER literature (and TUCA-HER, Eq. 1) would bias every ACS2 value
estimate; goal tasks here pay `ExactMatch { reward_on_reach: 1000.0 }` and zero otherwise.

### The achieved goal comes from the environment

A goal is not assumed to be a function of the observation. Perception goals alias: in 15 of
the 27 mazes in this repository the goal cell's 8-neighbour perception also occurs at another
walkable cell (MazeF3 and the pyalcs Woods100 among them), so `achieved == desired` on
perceptions is not the environment's success there. Maze4/5/7 and Woods1 are free of it.
Each environment chooses a goal representation it can report exactly.

### `M = S + G` without generic const expressions

`[Symbol; S + G]` in a generic signature is rejected on stable Rust (rustc 1.96: "generic
parameters may not be used in const operations"). `GoalLayout<S, G, M>` takes all three as
independent parameters and asserts `S + G == M` in an associated constant, evaluated after
monomorphization — the pattern `Multiplexer::CONTROL_BITS` already uses. `GoalConditioned::new`
references it, so a wrong triple is a compile error, not a runtime one. Agents stay generic
over one length `M` and never learn that part of their perception is a goal;
`GoalLayout::goal_positions()` is there for code that must know, such as diagnostics.

### ACS2 and ACS2ER run on goal tasks unchanged

`GoalConditioned<E, S, G, M>` implements `Environment<M>` for any `GoalEnvironment<S, G>` by
appending the desired goal to every observation, so an agent that has never heard of goals
learns a goal-conditioned task through it. `acs2-agents/tests/goal_port.rs` runs the unmodified `Agent` on
a goal corridor and pins determinism from the seed. `reset_with_goal` starts an episode on a
chosen goal, which evaluation needs.

The adapter owns the desired goal of the running episode and nothing else may change it: there
is no mutable access to the wrapped environment, because resetting it behind the adapter's back
would leave every later observation labelled, and every reward computed, for the old goal. The
goal is forgotten when an episode ends, so a step without a fresh reset is refused rather than
scored against a goal that no longer applies.

### Goal environments and geometry provenance

`acs2-envs/src/roles.rs` is the role registry. `VALIDATION_MAZES` pins P9's exact five
geometries and order (Maze4, Maze5, Maze7, Woods1, Woods100); it is independent of the
provenance catalogue, so adding a geometry cannot silently extend P9.
`PERFORMANCE_MAZES` is the existing 22-geometry ALCS comparison.
`RESEARCH_MAZES` names Maze4/5/6/7, Woods14, MazeMA and the pyalcs MazeF3/MazeB research geometries.
`RESEARCH_TASKS`, `VALIDATION_ORACLES` and `PERFORMANCE_BENCHMARKS` state the task families.
All four goal task families are implemented under `acs2-envs/src/goal/`.

Geometry and role are independent: the same Maze4 data drives the validated single-goal
`Maze` and the research goal maze. The data tree records kind and provenance, with one copy
of each geometry, while the role sets choose uses. The previous `maze_data` re-export shim
is removed; geometry types and lookup now live at `acs2_envs::maze::geometries`.
The `Maze` and multiplexer public paths stay unchanged.

```
acs2-envs/src/
  maze/mod.rs                 validated single-goal dynamics
  maze/topology.rs            walkable cells, pristine perception, shortest distances
  maze/knowledge.rs           pyalcs and multi-goal transition sets
  maze/geometries/mod.rs      MazeGeometry, MazeSource::{Pyalcs, Alcs}, lookup
  maze/geometries/pyalcs/     gym_maze geometry data
  maze/geometries/alcs/       ALCS geometry data
  goal/                       maze, bit_flipping, hand_eye, taxi, knowledge helpers
  roles.rs                    role sets, independent of provenance
  multiplexer.rs              MPX dynamics and knowledge, unchanged
```

**Geometry IDs are archive keys.** IDs including `-v0` and `-ounold` remain exactly as
committed in `reports/bench_rust.csv`, `reports/bench_rust_unold.csv` and `reports/unold_smoke.csv`.
Do not rename them to match the new module names. Directory and Rust identifier renames
are independent of these persisted keys. Historical documents in `docs/archive/` retain
the old names.

Paths below are relative to `acs2-envs/src/` unless stated otherwise.

| Geometry | Role | Definition |
|---|---|---|
| `Maze4-v0` | Validation (P7, P8, P11), performance (P9); Research (multi-goal; coordinate goals for F3/B) | `maze/geometries/pyalcs/maze4.rs` |
| `Maze5-v0` | Validation (P7, P8, P11), performance (P9); Research (multi-goal; coordinate goals for F3/B) | `maze/geometries/pyalcs/maze5.rs` |
| `Maze6-v0` | Research (multi-goal); added parity oracle | `maze/geometries/pyalcs/maze6.rs` |
| `Woods14-v0` | Research (multi-goal corridor); added parity oracle | `maze/geometries/pyalcs/woods14.rs` |
| `MazeMA-v0` | Research (multi-goal branches); added parity oracle | `maze/geometries/pyalcs/mazema.rs` |
| `MazeB-v0` | Research (coordinate goals); added parity oracle | `maze/geometries/pyalcs/mazeb.rs` |
| `MazeF3-v0` | Research (coordinate goals); added parity oracle | `maze/geometries/pyalcs/mazef3.rs` |
| `Maze7-v0` | Validation (P7, P8, P11), performance (P9); Research (multi-goal; coordinate goals for F3/B) | `maze/geometries/pyalcs/maze7.rs` |
| `Woods1-v0` | Validation (P7, P8, P11), performance (P9) | `maze/geometries/pyalcs/woods1.rs` |
| `Woods100-v0` | Validation (P7, P8, P11), performance (P9) | `maze/geometries/pyalcs/woods100.rs` |
| `Cassandra4x4-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/cassandra4x4.rs` |
| `Littman57-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/littman57.rs` |
| `Littman89-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/littman89.rs` |
| `Maze10-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/maze10.rs` |
| `Maze4-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/maze4.rs` |
| `Maze7-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/maze7.rs` |
| `MazeA-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazea.rs` |
| `MazeB-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazeb.rs` |
| `MazeD-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazed.rs` |
| `MazeE1-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazee1.rs` |
| `MazeE2-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazee2.rs` |
| `MazeE3-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazee3.rs` |
| `MazeF2-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazef2.rs` |
| `MazeF3-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazef3.rs` |
| `MazeF4-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/mazef4.rs` |
| `MiyazakiA-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/miyazakia.rs` |
| `MiyazakiB-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/miyazakib.rs` |
| `Woods1-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/woods1.rs` |
| `Woods100-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/woods100.rs` |
| `Woods101-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/woods101.rs` |
| `Woods101_5-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/woods1015.rs` |
| `Woods102-ounold` | Performance (ALCS comparison) | `maze/geometries/alcs/woods102.rs` |

| Environment or task | Role | Definition |
|---|---|---|
| `Maze` | Validation oracle; P9 and ALCS performance | `maze/mod.rs`, `roles::VALIDATION_MAZES`, `roles::PERFORMANCE_MAZES` |
| Multi-goal GoalMaze (Maze4/5/6/7) | Thesis research tasks | `goal/maze.rs`, `roles::RESEARCH_MAZES` |
| GoalMaze (MazeF3/MazeB, coordinates) | Research bridge to predecessor results | `goal/maze.rs`, `roles::RESEARCH_MAZES` |
| Single-goal GoalMaze | Validation bridge to `Maze` | `goal/maze.rs`, `acs2-agents/tests/goal_maze.rs` |
| BitFlipping | Research into the goal-conditioning limitation; HER relabeling oracle | `goal/bit_flipping.rs`, `acs2-agents/tests/bit_flipping.rs`, `roles::RESEARCH_TASKS` |
| HandEye | Thesis research; simulator and knowledge parity oracle | `goal/hand_eye.rs`, `acs2-envs/tests/hand_eye.rs`, `roles::RESEARCH_TASKS`, `roles::VALIDATION_ORACLES` |
| Taxi | Thesis research; gym transition-table parity oracle | `goal/taxi.rs`, `acs2-envs/tests/taxi.rs`, `roles::RESEARCH_TASKS`, `roles::VALIDATION_ORACLES` |
| Goal-port corridor | Validation of goal layout, objective and adapter | `acs2-agents/tests/goal_port.rs` |
| Multiplexer | Additional MPX scaling research and performance | `multiplexer.rs`, `roles::PERFORMANCE_BENCHMARKS` |

The geometry reorganization changes no dynamics, matrix, cap, fixture or archived measurement.
The ALCS geometry tests keep their assertions and warning baseline, now under
`acs2-envs/tests/performance_geometry.rs`.

### GoalMaze — task, representation and starts

`goal::maze::GoalMaze<E, G>` implements `GoalEnvironment<8, G>` with the sealed encodings
`Coordinates` and `NeighbourPerception`. The convenient aliases are `CoordinateGoalMaze`
(`G=2`, joined length 10) and `PerceptionGoalMaze` (`G=8`, joined length 16).
Observation always has pyalcs's eight neighbour symbols, including the original `9` landmark.
Coordinate goal symbols are raw `Token(row as u8), Token(column as u8)`; perception goal
symbols use pyalcs's ASCII digit alphabet. No learning code or `Configuration` changes.

`multi_goal` takes an explicit cell pool and positive cap. `all_walkable` includes both `0`
and `9` cells. The desired goal is uniform in the pool and the start uniform over all
walkable cells except that goal, using one bounded draw and skipping the excluded index.
The pool does not restrict starts. `reset_with_goal` accepts every pool goal; `reset_at` is
a deterministic start/goal entry point. `goal_pool`, `goal_cells`, `position`, `step_cap`
and `distance_to_goal` give the runner the data it needs. None is an agent goal-set port.
The shortest distance is over the eight compass moves, including diagonal moves permitted
by pyalcs, and also supports unambiguous goals outside the real pool; `None` means a
wall/invalid start, an unknown or ambiguous goal, or no route. The unchanged
ALCS Woods101_5 and Woods102 geometries contain disconnected walkable areas.

In multi-goal mode `9` is traversable and can be entered and left. It remains visible as `9`
in every pristine perception but has no native reward or terminal status. Converting it to
`0` would alter the validated perception alphabet; making it absorbing would remove real
start/goal pairs. Every step reports an achieved goal encoded from the actual cell, never
read back from the observation. `terminal_state` is false, and the objective alone decides
success (`ExactMatch`, 1000/0). The cap sets `time_limit_reached`; the port and adapter keep
termination and truncation separate and give success priority on the limit step. Direct
steps after either kind of episode end are refused until reset.

For perception goals, construction checks each pool cell against **all** walkable cells.
A twin outside the pool is still grounds for refusal; silently dropping ambiguous goals
would alter the caller's task distribution. Coordinates retain the full pool on every
geometry. Maze4/5/6/7 have 27/37/37/36 walkable cells respectively, all with unique
perceptions. MazeB has 20 of 26 unique, MazeF3 7 of 9. In the original 27-geometry
catalogue, 15 geometries have a reward-cell twin: 81 twin cells in all, 40 of them in
MazeE3, confirmed exhaustively. MazeF3's `(1,4)` and `(3,3)` both see
`11111101`; the coordinate twin test enters `(3,3)` with desired `(1,4)` and gets zero.
`goal_at` can encode an achieved cell outside the real pool; it does not authorize that
encoding as a desired pool goal or make ambiguous perception relabeling safe.

`single_goal` fixes the pool to the reward cell and uses the geometry's cap;
`single_goal_with_cap` permits an explicit cap. Its reset consumes **no goal draw** and uses
exactly `Maze::reset`'s row-major path-cell list and one bounded start draw. This is a
validation bridge, separate from the uniform multi-goal start distribution. Coordinate
single-goal mode works on every geometry; perception single-goal mode still refuses twins
(including Woods100 and MazeF3).

### Added pyalcs geometries and reference provenance

Maze6 is copied from `gym_maze.envs.Maze6`, with cap 50. Exhaustive probes and a direct
matrix comparison pin its only difference from Maze7: `(3,5)` changes from wall to path.
The pyalcs MazeF3 and MazeB matrices equal the respective ALCS matrices byte for byte, but
pyalcs caps are 50 versus ALCS's 200. The research set chooses new `MazeF3-v0` and `MazeB-v0`
data with the reference caps; the archived `-ounold` versions stay in the performance set.
Explicit research caps are still constructor parameters. Reusing the ALCS variants would
hide the inherited cap difference behind the geometry ID. These additions do not enter
`VALIDATION_MAZES` or the 22-geometry performance set.

`baseline/dump_goal_maze_references.py`, run in the locked baseline environment, creates
`fixtures/goal_maze_probes.json` for these three additions. The original P7 and episode
fixtures remain byte-untouched. New tests compare every path cell times eight actions,
including perceptions, rewards and terminal flags.

### Maze knowledge — two denominators with explicit names

`maze::knowledge::pyalcs_transitions` (`MazeKnowledgeSet::PyalcsPaths`) reproduces
`gym_maze/utils/utils.py:get_all_possible_transitions`: all moves from `0` cells to
non-wall cells, no wall bumps, no starts at `9`. Duplicate perceptual transitions are kept,
so geometry aliases retain pyalcs's weighting. A physical move with identical before/after
perceptions is still included. Maze4 has exactly 115 transitions.

`multi_goal_transitions` (`MultiGoalWalkable`) adds moves **out of `9`**, which a multi-goal
agent can now make. It still excludes wall bumps to keep the measure comparable. This is
the appropriate world-model denominator for the multi-goal task; the pyalcs denominator
remains the literature reference. `goal_transitions<G, M>` appends wildcard goals to both
ends through `GoalLayout<8, G, M>`, matching the ACS2HER maze scripts' knowledge convention.
The multiplexer generator and its inclusion of no-change transitions are unchanged.

`fixtures/maze_knowledge.json` stores 3073 reference transitions for all 30 geometry
variants plus networkx shortest distances between all walkable cells. Rust comparison
uses sorted **multisets**, not sets. Each entry records its reference ID, native cap,
matrix comparison and whether the reference class can initialize. For differing ALCS
matrices (Maze7, MiyazakiA, Woods1, Woods101_5, Woods102), the unmodified pyalcs utility
runs on the exact ALCS matrix; the native pyalcs matrix is retained separately. This proves
the generator convention without pretending that the geometries are identical.

Two native reference classes, Woods101demi and Woods102, assert during construction because
their matrices contain multiple reward cells. The dumper extracts those literal native
matrices only for comparison and records `reference_initializable=false`; it does not patch
the reference. Their ALCS geometries have one reward and can be passed to the unmodified
knowledge utility normally. Native environment parity is not claimed for these two.

### BitFlipping — canonical HER task and the ACS2 limitation

`goal::bit_flipping::BitFlipping<N>` implements `GoalEnvironment<N, N>`. State and goal
use ASCII `0/1` symbols, action `i` flips exactly position `i`, and the goal stays fixed.
`new` uses cap `N`; `with_step_cap` takes a positive explicit cap. Start and goal are
uniform binary vectors conditioned on being different. `reset_with_goal` samples that
same conditional start distribution. `reset_at` supports deterministic oracles, and
`distance_to_goal` is the exact Hamming distance. The whole real goal pool is exposed as
a lazy `BitGoals<N>` iterator to avoid allocating `2^N` vectors in an environment.
`knowledge_transitions` lazily enumerates every binary state times every action.

The task follows [Andrychowicz et al., HER, §3.1 and Appendix A](https://arxiv.org/abs/1707.01495)
in its bit dynamics, episode cap and success at any visited step. Two deliberate differences:
our objective pays 1000 for reach and zero otherwise rather than the paper's 0/−1, because
ACS2 ranks by `q*r`; and reach immediately terminates, whereas the paper describes
fixed-length episodes with an any-step success measure. Starts already satisfying the goal
are excluded explicitly. The cap truncates an unsuccessful episode and success wins on
its final step.

This is a research task about a limitation, not a claim that every canonical HER task
supports an unchanged ACS2 goal-conditioned value. Covering specifies positions that
changed; subsequent specialization comes from failed anticipations and their marks.
In BitFlipping, the transition rules never fail in another goal context, so no goal
position is added to a condition and reward estimates remain on goal-agnostic classifiers.
Walls in a maze, or the held/unheld context in HandEye, can create those failures and make
a goal position a mark difference. HER only changes goals and rewards, not transitions;
therefore it cannot itself supply the missing failed anticipations. This is a working
criterion for selecting tasks, not a theorem about all ACS2 variants or all configurations.

`no_failed_anticipation_means_acs2_cannot_specialize_on_bit_flipping_goals` runs unchanged
ACS2 through the adapter, N=4/6/8, seeds 42–44, GA off and on, 300 exploration episodes.
After each episode it requires wildcard goal condition/effect positions and no marks;
the final population is exactly `2*N`. Exhaustive N=4 tests check every start/goal/action,
non-negative objective rewards, termination versus truncation at cap one, flip index,
and Hamming distance. Seeded adapter tests pin the goal suffix and `reset_with_goal`.
The task remains useful for exact relabeling oracles even though unchanged ACS2 cannot
learn goal-dependent values here. This task remains outside the maze HER comparison.

### HandEye — simulator parity and block-position goals

`goal::hand_eye::HandEye<SIDE, S>` enforces `S=SIDE*SIDE+1`; aliases `HandEye3`,
`HandEye4`, `HandEye5` have state lengths 10/17/26 and joined lengths 12/19/28.
The pure `HandEyeState` holds gripper `(x,y)`, block `(x,y)` and held status. A held block
must occupy the gripper cell. Actions are N, E, S, W, grip, release in simulator order;
borders block moves. The row-major observation uses `w/b/g`; the gripper hides an unheld
block below it, a held block appears as `b`, and the tactile symbol is `0/1/2` with
`note_in_hand=True`. Coordinates are raw token values `(x,y)`, unlike the maze's `(row,col)`.
The achieved goal always comes from the physical block position, including when hidden.

The desired goal is uniform over all `SIDE*SIDE` cells except the block's start.
The default start distribution is exactly the simulator's distribution: uniform block,
half held (gripper at block), otherwise an independently uniform gripper. This is **not**
uniform over the reachable states: a particular held state is `SIDE*SIDE` times as likely
as a particular unheld state. `reset_with_goal` conditions that same distribution on
block position differing from the desired goal. Constructor caps are positive and explicit.
Seeded draw-order tests pin the default distribution; evaluation never needs an agent goal pool.

Success uses the Fetch block-position convention: transport into the goal while still
holding the block pays 1000 and terminates, with no release requirement. Requiring a release
would add an extra predicate and make the task different from the chosen position goal.
Distance is zero if the block is already at the goal; otherwise held starts need block-to-goal
Manhattan distance, and unheld starts need gripper-to-block distance + one grip + transport.
All distances are checked against networkx BFS over the independent simulator fixture.
`states`, `goal_pool`, `state`, `distance_to_goal`, `reset_at` and `reset_with_goal` provide the
runner and deterministic oracles with world state and real goals.

`baseline/dump_hand_eye_references.py` runs the unmodified simulator on every reachable
state times six actions: 90/272/650 states and 540/1632/3900 probes for grids 3/4/5.
`fixtures/hand_eye.json` records complete before/after perceptions and physical states.
Knowledge comes directly from `gym_handeye/utils/utils.py:get_all_possible_transitions`:
only perception-changing transitions, 258/848/2130 respectively. Rust compares multisets,
keeping multiplicities, and checks every admissible start/goal/action's objective and flags
at cap one. A held block reaching the goal on a later cap step also terminates exclusively.
The fixture catches a held block not moving with the gripper, an x/y swap, changed action
order, a visible gripper hiding/holding the wrong symbol, and a tactile sensor missing `2`.
The reference's sequential goal generator is deliberately absent: this task uses block
position goals, not its move/grip/release sequence. No claim covers `note_in_hand=False`.

### Taxi — a four-goal delivery task

`goal::taxi::Taxi` implements `GoalEnvironment<3,1>` (joined length 4). Observation is
raw numeric tokens `(row,column,passenger_location)`, with 0–3 for R/G/Y/B and 4 for in
Taxi; the desired goal is a stand token, and achieved is the actual passenger location.
Being in the taxi at the goal stand is not success: dropoff must place the passenger there.
The pool has exactly four goals; its small size is a task property, not grounds for adding
artificial destinations. All caps are explicit positive constructor parameters.

The pure `TaxiState::after_action` implements gym 0.23's 5×5 map and action order
south, north, east, west, pickup, dropoff. Dropoff at any stand places the passenger there;
only the desired stand ends the goal task. Illegal actions and wall bumps leave state
unchanged. Native gym rewards −1/−10/+20 are replaced by the shared 0/1000 objective;
no native penalty enters ACS2. Each state-changing transition is independent of the desired
stand, so it remains valid under goal relabeling. Gym 0.23's successful dropoff explicitly
sets passenger location to the destination; it does not leave the passenger in the taxi.

Reset is uniform over gym's 300 admissible initial tuples: taxi in any of 25 cells,
passenger at one of four stands and destination at a different stand. `reset_with_goal`
conditions on the chosen destination and `reset_at` permits deterministic admissible starts.
`goal_pool`, `state` and BFS `distance_to_goal` expose what the goal measurement layer needs. Distances count
pickup and dropoff actions as well as movement and include all internal walls.

`baseline/dump_taxi_references.py` reads the pinned gym transition table `P`: 500 encoded
states × six actions = 3000 probes. All decoded next states match Rust exactly, including
states outside the initial distribution. Native done flags agree with the goal objective
for starts whose passenger is not already at the desired stand; starts already satisfying
the goal are refused by task resets. Networkx distances agree for all 125 physical states
and four goals. The fixture also pins the 300 equally weighted initial states.
Importing gym 0.23's toy-text package requires `pygame` even with no rendering, so baseline
now pins `pygame==2.6.1`; gym and numpy pins are unchanged. Reference source is unmodified.

There is no pyalcs Taxi knowledge utility. `knowledge_transitions` enumerates all 125
physical states × six actions and keeps only observation-changing transitions, following
HandEye's convention. There are 348 transitions. It does not multiply them by the four
unused destination labels. The exhaustive `P` comparison validates this set independently;
no claim is made that it is a literature denominator.

The tests catch missing taxi walls, wrong action ordering or stand coordinates, passenger
removal on wrong-stand dropoff, rewarding proximity while still carrying the passenger,
negative native rewards leaking into the task, cap/goal flag swaps, and a wrong suffix offset.
Wrong-stand dropoff stays active before the cap; cap-one success terminates exclusively.
Seeded goal evaluation covers every real goal. Native reward parity is deliberately not
claimed: those rewards are replaced by the objective.

### Goal environment interface and exact random-policy sparsity

The core port stays unchanged. The runner can read each concrete environment's `step_cap`,
`goal_pool`, current physical state (`position` for mazes, `state` for the other tasks), and
`distance_to_goal`; every task implements `reset_with_goal` for its real pool and provides
`reset_at` for deterministic oracles. BitFlipping's full binary pool is lazy; other pools
are slices. Coordinate maze distances also work for valid achieved goals outside the real
pool. Perception distances refuse ambiguity. `goal::knowledge::with_wildcard_goals<S,G,M>`
lifts any state-only knowledge iterator to joined perceptions, with wildcard suffixes on
both ends. Maze's named generators keep their own convenience wrapper.

The pool belongs to the runner, not the agent. TU still collects desired goals from the
agent's episodes. These environment implementations provide task dynamics; the goal-agent
contract, budget accounting and evaluation live in the measurement layer below. HER agents are constructed by the measurement layer, as described below. Randomness enters only via
the injected `RandomSource`; callers use separate seeded ChaCha streams for environment,
agent and evaluation. Tests pin same-seed resets and complete trajectories for every task.

`baseline/compute_random_policy.py --out <outside-checkout.json>` computes the following
success probabilities **exactly as rational numbers**, storing those fractions alongside
rounded decimal views. This is an analytical environment tool, not a training runner.
For an A-action kernel, count sequences of length t hitting the goal by t: start with
`C_0(s,g)=1[s reaches g]`; at a reached state `C_t=A^t`, otherwise
`C_t(s,g)=sum_a C_(t-1)(next(s,a),g)`. Integer counts divided by `A^t` give the absorbing-state
probability. Average with the exact task start and desired-goal weights. No simulation,
RNG, fitted model or floating-point recurrence enters the calculation. BitFlipping uses
its Hamming-distance birth/death chain and binomial initial weights instead of all `2^n`
states. Python `Fraction` retains exactness at caps up to 200.

All tables are **percentages**. Maze starts/goals range over all walkable cells, including
`9`, with start != goal and eight uniformly sampled actions. BitFlipping conditions out
already-reached starts. HandEye uses the simulator's half-held distribution, then conditions
out the desired block location, and succeeds without release. Taxi uses gym's exact
300-state initial distribution and six actions. These are baselines for the pilot grid to choose
configurations from, not evidence about ACS2 or HER policy quality.

Maze cap columns, descending:

| Task | 50 | 25 | 20 | 10 | 5 | 2 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maze4-v0 | 46.302073 | 29.331725 | 25.065609 | 15.005831 | 8.645630 | 3.939637 | 2.101140 |
| Maze5-v0 | 31.587719 | 19.421485 | 16.521240 | 9.844277 | 5.688921 | 2.604167 | 1.388889 |
| Maze6-v0 | 32.504069 | 20.172753 | 17.190554 | 10.264440 | 5.927366 | 2.709741 | 1.445195 |
| Maze7-v0 | 30.863918 | 19.652193 | 16.846240 | 10.188956 | 5.923050 | 2.715774 | 1.448413 |

| Bits (= cap) | Success (%) |
|---:|---:|
| 4 | 21.041667 |
| 5 | 13.135484 |
| 6 | 7.935691 |
| 7 | 4.696347 |
| 8 | 2.720795 |
| 9 | 1.551231 |
| 10 | 0.871945 |
| 11 | 0.484560 |
| 12 | 0.266658 |
| 13 | 0.145554 |
| 14 | 0.078896 |
| 15 | 0.042509 |
| 16 | 0.022786 |

| Cap | HandEye 3 (%) | HandEye 4 (%) | HandEye 5 (%) |
|---:|---:|---:|---:|
| 1 | 2.777778 | 1.666667 | 1.111111 |
| 2 | 4.681070 | 2.795139 | 1.859259 |
| 5 | 8.554813 | 5.097683 | 3.389626 |
| 10 | 12.315083 | 7.271381 | 4.811615 |
| 20 | 16.594623 | 9.545986 | 6.215131 |
| 30 | 19.610849 | 10.972070 | 7.018367 |
| 50 | 24.739549 | 13.196164 | 8.167293 |
| 100 | 35.772248 | 18.023233 | 10.510389 |

| Cap | Taxi success (%) |
|---:|---:|
| 50 | 0.333072 |
| 75 | 0.809786 |
| 100 | 1.426356 |
| 150 | 2.938676 |
| 200 | 4.673316 |

Maze4 cap 50 is **46.302073%**, rather than the probe's finite-sample 49–53% range; it is
still not a sparse task. Caps around 2–5 reduce the four maze baselines to roughly 3–9%.
Taxi cap 50 is **0.333072%**, not a mathematical zero; seeing no successes in a finite probe
is consistent with that probability. At cap 200 it is 4.673316%. BitFlipping n=8 is
2.720795% and n=16 is 0.022786%. HandEye g=3 cap 30 is 19.610849%, g=4 cap 50 is
13.196164%, and g=5 cap 50 is 8.167293%. Changing HandEye's initial holding probability or
requiring release would invalidate these numbers.

`baseline/test_random_policy.py` validates the counting method against every action
sequence for four-bit flipping, the maze one-step edge count, the HandEye one-step
half-held distribution and Taxi's impossible delivery in its first two steps. These four
analytical tests are separate from the 45 existing tests under `tools/`. The JSON table and
one-off report stay outside the checkout; the reproducible calculator and key numbers live
here. No archived measurement under `reports/` is edited.

### Single-goal equivalence and mutation coverage

`acs2-agents/tests/goal_maze.rs` compares coordinate single-goal `GoalConditioned` against `Maze` on all
30 geometries, seeds 42–44, 20 complete random-action episodes per case: reset state and
position, every next observation's state part, reward, termination and truncation.
For learning, all eight pyalcs geometries, the same seeds and 100 exploration episodes are
compared after **every episode**, with GA off and both agents in the same
truncation mode (each mode is checked): steps, total reward, population order and
size, first-eight condition/effect/mark attributes, action, numerosity, experience, ALP/GA
timestamps, `ee`, and bit patterns of `q`, `r`, `ir`, `tav`, plus agent RNG state.
Coordinate suffixes always pass; perception suffixes pass wherever construction is safe.
Suffix condition/effect positions remain wildcards and each suffix mark holds at most one
symbol. Full marks across dimensions are not equal: a constant suffix may be recorded in a
mark, but cannot contribute a difference. No equality claim is made for GA-on learning.

The tests catch: goal derived from the perception (MazeF3 coordinate twin), swapped terminal
and truncation flags, wrong goal join offset (adapter suffix and bridge state), extra goal
RNG drawing or altered start enumeration in single-goal mode, lost/relabelled `9` landmarks,
perception-twin checks restricted to the pool, omitted reward-cell departures, inclusion of
wall bumps or starts at `9` in the pyalcs set, collapsed duplicate transitions, and incorrect
shortest distances including disconnected cells. Every coordinate transition on every
geometry is checked against physical cell success and the objective at cap one; this also
pins non-negative rewards and success winning on the limit step. Seeded reset/move parity
and complete start-index enumeration pin determinism and the conditional uniform start.
The tests do not prove arbitrary future objectives, GA-on equivalence, or safe HER relabeling
with ambiguous perception goals; those are outside this bridge's contract.

### Separate random streams

`ChaChaRandomSource::from_seed_and_stream(seed, stream)` gives each consumer of one seed its
own ChaCha stream; stream 0 is `from_seed(seed)` exactly. The existing runners hand the
environment and the agent the same seed on stream 0, so both draw the same word sequence.
That stays as it is — changing it would change every archived result and the P9 gate — and
the goal line gives agent, environment and evaluation separate streams.

### Why a plain goal suffix is enough — measured before building

The worry was that ALP never specializes on goal positions, because dynamics do not depend on
the goal, leaving values goal-agnostic and trajectory utility tied across goals. `tu_probe`
measured it on Maze4 with a goal drawn per episode from all 27 walkable cells or from a fixed
subset of 4, perception and coordinate goals, goal-conditioned ACS2 and a store-time HER,
3 seeds, up to 2000 episodes.

**What counts as the agent's value.** `Q(s,a|g)` is the maximum fitness over the
change-anticipating classifiers of the action set for `s‖g`, and `V(s|g)` its maximum over
actions — exactly the classifiers `best_change_anticipating_action` and
`Population::get_maximum_fitness` consult. The first version of the probe took every matching
classifier; an independent review pointed out that a goal-specific no-change classifier the
agent never consults could then create goal dependence on its own. The probe now reports both
scopes, and `a_goal_specific_classifier_the_agent_ignores_moves_only_the_all_scope` pins the
difference. Chance baselines are averaged over the same trajectories as the hits they are
compared with — those whose utility has a unique maximum.

After 2000 episodes, agent scope: 66–87% of all classifiers and 69–89% of change-anticipating
ones specify a goal symbol (0% with a fixed goal — the variation is the cause: marks record the
goal of a failure like any other wildcard position, and `get_differences` specializes on it);
`V(s|g)` differs across goals on 37–99% of steps; the utility argmax is unique for 77–99% of
trajectories and names the goal nearest the trajectory at 0.64–0.80 against a chance rate of
0.37–0.58, with rank correlation to proximity 0.25–0.52. Utility is not flat. Per seed, 23 of
24 seed-configurations beat chance by at least 0.10; one sits at chance with a positive rank
correlation. Its margins are small (2–5% of the maximum). Early in training it is weak rather
than inverted — at 125 episodes the mean rank correlation is 0.04–0.35 and the 27-goal
perception ACS2 configuration is at chance, with single seeds down to −0.19 against chance.
The goal specialization that produces it grows the population 3–7x against the single-goal
task. The all-classifier scope reproduces the first version exactly, 120 rows by 19 fields.

HER relabels with achieved cells whether or not they belong to the goal subset. That is the
definition of HER — its goals are the non-target states a trajectory reached — and it is what
trajectory utility is meant to complement with goals from the real set.

What is deliberately absent: an agent goal-set API (the real goal set is the set of desired goals an
agent has been given — TUCA-HER collects it from episodes), checkpointing of goal agents, and
any change to `Classifier`.

## Goal measurement layer

`acs2-measure` is a separate workspace package. Its CLI takes a typed research-task name,
positive episode cap, an explicit goal pool (`full` or listed real goals), encoding, agent,
seeds, ordered environment-step evaluation points and an output path outside the checkout.
The task registry is `acs2-envs::roles::ResearchTask`; validation oracles and performance
benchmarks are typed there too. `VALIDATION_MAZES` and geometry IDs remain unchanged. This
package keeps experiment policy and output formats out of `acs2-core` and the MPX binaries;
adding these to `acs2-bench` would mix thesis metrics with the multiplexer path.

The runner owns the environment-step counter. One `GoalAgent::train_episode` call receives
one `TrainingEnvironment` episode; a second reset, a step outside the episode or an
unfinished episode fails. Evaluation is taken after the first completed episode meeting
each nominal point, without cutting it. The actual count and nominal point are both in the
row; overshoot is strictly less than the configured cap. An agent's returned trial metrics
never set the budget. This excludes the K-heads/K-episodes-per-trial comparison defect.
`MeasuredEnvironment` also exposes the desired goal and the last `GoalTransition`: its raw
`GoalStep` contains the achieved goal and time-limit state, while its `GoalOutcome` keeps
termination and truncation separate. An agent can retain steps until the episode ends and
call `relabel` on any retained step. That method calls the task environment's own objective
through `GoalStep::outcome`, the same function used for the original transition. A MazeF3
coordinate test checks that relabeling the perception twin `(3,3)` with `(1,4)` neither
pays nor terminates, while entering `(1,4)` does both. `MeasuredEnvironment::episode_start`
exposes the original `GoalStart` after reset, including the achieved goal of the initial
state. The runner does not give the agent the full goal pool; agents needing a candidate
set collect desired goals from their own episodes. Deriving achieved goals from
observations would confuse MazeF3's twins; copying reward logic into agents would let
training and relabeling disagree. The unchanged core `LearningAgent` API still receives
an `Environment` from the wrapper.

`GoalAgent` separates training, a named evaluation policy, read-only action and value
selection, update counts, and component-size reports. `CoreAgent` adapts the unchanged
`LearningAgent` implementations of ACS2 and ACS2ER. `TrainingEnvironment` supplies their
goal-concatenated observations while retaining the raw goal step. `CoreAgent` declares
`greedy_change_anticipating_population`: `BestAction` selects from the population on
state concatenated with desired goal, and the reported first-action estimate is the
`MaxFitnessBootstrap` maximum over that action set. A future multi-population agent must
implement `eval_action` for its actual deployed policy and aggregate its population costs;
the runner neither selects head zero nor assumes one population. It does not call
`run_exploit_trial`, whose reinforcement-learning update would invalidate evaluation.

Evaluation creates a separate environment and tie-break generator, never borrows the
training generator or mutable population. It resets to each specified start–goal pair,
then reports cap success, mean steps among successes, mean ratio of successful steps to
shortest distance, and weighted means of first-action estimate, realized discounted return,
and their difference for all pairs and for successful pairs. The successful-pair means are
absent when there are no successes. Per-start actions, estimates and returns are available
with `--per-start`; the CLI omits them by default so long grids stay compact. Small tasks
use all pairs with their task-defined weights; BitFlipping with more
than 20,000 pairs uses a fixed 8,192-pair sample and reports a Bernoulli standard error.
The seed and stream of that sample are fixed and recorded. A random rollout would be
cheaper but would add avoidable noise for the small candidate tasks. An exploitation trial
would learn, so it is not an evaluation substitute.

The random-policy floor uses absorbing-state dynamic programming on the task's complete
deterministic transition kernel, with uniform actions and exactly the evaluation's
start–goal weighting. BitFlipping uses an equivalent Hamming-distance recurrence. Exhaustive
BitFlipping uses binomial start-distance weights; sampled BitFlipping weights the recurrence
by the realized fixed sample. Reachability uses that sample's pair weights too. Consequently
the floor and ceiling in every row describe the same evaluated distribution as success;
the full-law analytical values are not emitted for sampled rows. At BitFlipping16 cap 1 the
fixed sample has one distance-one pair, giving a floor of `1/131072` and a ceiling of
`1/8192`, unlike the full-law `1/65535` and `16/65535`. These are exact probability
algorithms represented as
`f64` in output; the fixed rational oracles independently test key values. Maze4 cap 5
has floor `2833/32768` with all 27 goals and `334385/3407872` with the restricted
`[(2,5),(5,5),(6,3),(6,4)]` pool. HandEye4 cap 50 has floor
`0.13196163920912146`. The ceiling is the weighted share whose exact shortest distance
is within the cap. Two other fields distinguish a reachable pair beyond the cap from a
missing or ambiguous distance. A simulation-derived floor or a ceiling based only on
whether the goal is ever reachable would misstate short-cap tasks.

The preset lists every `Configuration` field instead of silently inheriting
`default_protocol()`: eight or six task actions, β `0.05`, γ `0.95`, θi `0.1`, θr `0.9`,
θexp and θas `20`, θga `100`, μ `0.3`, χ `0.8`, `u_max=100000`, ε `0.8`, initial
q/r/ir `0.5/0.5/0`, GA/PEE/planning off, subsumption on, Pyalcs ALP generalization,
and corrected truncation bootstrap. ACS2ER uses a 10,000-sample FIFO, warmup one and
three updates per environment step, a volume reserved for replay-based successors.
Streams from one seed are agent `1`, training environment `2`, evaluation policy `3`,
restricted-pool draw `4`, evaluation-pair sample `5`, evaluation environment `6`.
The full-pool tasks keep their native reset draw order; restricted HandEye, Taxi and
BitFlipping draw a real goal then call the task's `reset_with_goal`, retaining its
goal-conditioned start law. A hidden default, shared random generator or a restricted
pool that silently falls back to all goals would make cross-agent comparisons opaque.

Costs are cumulative at each evaluation point. Environment steps and completed episodes
come from the environment wrapper. ACS2 makes one online RL update per stepped
transition; ACS2ER's replay count follows its buffer length, warmup and sampling rule
exactly. `Population::form_match_set` increments an opt-in thread-local counter by one
formation and the current population length in classifier–perception tests. This existing
core hook does no matching, learning or random draw and is unchanged in this round. A
guard disables counting on normal exit and during unwinding, including a caught agent
panic. Evaluation pauses the counter, so training cost is not inflated by exhaustive
measurement. The output keeps population classifier count and numerosity
separate from inline classifier bytes, mark-entry count and a known-byte lower bound;
replay sample count and payload bytes are separate, as is future trajectory storage.
Allocator overhead, `BTreeSet` node overhead and unused vector capacity are not included
in these logical sizes. Peak RSS would not separate components and is not used. Cumulative
training and evaluation wall seconds are separate fields, with their sum provided for
convenience. Every row includes the runtime host name and CPU model; time remains secondary
because shared-node load changes it. A reusable read-only test runs identical training
with and without evaluation points and compares the full agent snapshot. It covers ACS2
and ACS2ER and rejects an agent that mutates interior state through `eval_action(&self)`;
the receiver type alone cannot guarantee read-only behavior.

One schema-2 JSONL row represents configuration × agent × seed × evaluation point. The
runner emits it immediately after evaluation; the CLI writes and flushes it before the
next training episode. It repeats the build-time commit and source state (`clean`, `dirty`
or `not_git_checkout`), preset, pool, encoding, distribution, floor and reachability
fractions, costs, component sizes and aggregate diagnostics. Build provenance comes from
the `acs2-measure` build script rather than a Git query in the run directory. The output
uses `goal_pool: "full"` for a task's complete pool and lists goals only for a restricted
pool; this avoids repeating the 65,536 BitFlipping16 goals in every row. The output
guard rejects output inside any Git repository, including a linked worktree, by checking
the output path's runtime ancestors for `.git`; it does not require the source path used
at build time to exist. Holding all rows until completion would lose finished evaluation
points on interruption; querying Git at run time could name a different checkout or no
commit. A process killed during a write can leave an incomplete final JSONL line, which
readers must discard. Each complete row remains interpretable without its siblings. Raw
experiment files stay outside Git repositories and are never added to `reports/`. Tests
pin the floor against independent rational references, read-only evaluation,
environment-owned budget, declared policy, fixed streams, replay volume and goal-pool
conditioning.

## Pilot grid: ACS2 and ACS2ER on ten goal configurations

This registered grid predates the supervisor's train/validation/test goal protocol.
Its maze results are a pilot, not the final thesis comparison. HandEye, Taxi and
BitFlipping results describe limitations outside the main discrete multi-goal maze
comparison. The registration, data contracts and original tooling remain fixed;
`experiments/README.md` indexes the question, provenance and reproduction commands.

The accepted grid fixes seeds 42–61, the thesis preset, equal interaction budgets and
points for both agents, and the goal pools below. Plan SHA-256:
`862f77785f1cf73fc58e81a88fabeac4b708ee908082f227a499d5cb2e4efb98`.
Measurement commit `af3ce49b2df0f5a764efb49be9c48da54ebe0040`, clean musl binary
SHA-256 `1643a9e5c365cbc43fb119cc5d5d136b680303f66bd77d4ff06c765ad0a7ec72`.
All 400 selected runs and 3,800 rows passed manifest/provenance checks; both seed-42
agents in every configuration match the pilot in 8,550 learning fields. Raw rows and
full analysis remain outside the checkout in the archived pilot grid.

The primary score is the arithmetic mean success over registered points **within each
seed**, with equal point weights. It is not a step-weighted integral. Values below are
mean ± SE across 20 seeds; paired ER−ACS2 intervals use Student t(19). These are marginal
95% intervals, without simultaneous multiplicity adjustment. They do not identify a
causal mechanism or establish convergence.

| Configuration | ACS2 score ± SE | ACS2ER score ± SE | Paired ER−ACS2 [95% CI] | Registered verdict |
|---|---|---|---|---|
| bitflip8_c8_full | 0.0064453 ± 0.0003737 | 0.0075884 ± 0.0002823 | 0.0011431 [0.0001608; 0.0021254] | floor_baselines_retain_for_successors |
| handeye4_c50_p4 | 0.3070677 ± 0.0145898 | 0.3081432 ± 0.0175754 | 0.0010755 [-0.0376943; 0.0398453] | compare |
| maze7_c10_full | 0.1871944 ± 0.0033240 | 0.1463968 ± 0.0037976 | -0.0407976 [-0.0511991; -0.0303961] | compare |
| handeye4_c50_full | 0.2492734 ± 0.0097329 | 0.2211413 ± 0.0069083 | -0.0281322 [-0.0537877; -0.0024766] | compare |
| maze6_c10_full | 0.1866517 ± 0.0031975 | 0.1462012 ± 0.0044128 | -0.0404505 [-0.0535013; -0.0273996] | compare |
| maze6_c10_p4 | 0.4071875 ± 0.0099269 | 0.3809375 ± 0.0077742 | -0.0262500 [-0.0583797; 0.0058797] | compare |
| handeye5_c50_full | 0.1170219 ± 0.0028896 | 0.1070583 ± 0.0027437 | -0.0099635 [-0.0185153; -0.0014118] | compare |
| maze4_c5_p4 | 0.6241346 ± 0.0062924 | 0.6200481 ± 0.0140070 | -0.0040865 [-0.0364193; 0.0282463] | compare |
| maze4_c5_full | 0.2196296 ± 0.0040457 | 0.1938604 ± 0.0034072 | -0.0257692 [-0.0373519; -0.0141865] | compare |
| taxi_c200_full | 0.0029500 ± 0.0007747 | 0.0070833 ± 0.0014061 | 0.0041333 [0.0006426; 0.0076241] | floor_baselines_retain_for_successors |

The registered floor verdict uses the **final-point** lower confidence bounds relative
to the row's exact random-policy success; retain these configurations for HER/TU/VCP
without ranking the baselines. Otherwise ACS2 at the first point reaching at least 90%
of task reachability would be too easy; no configuration meets that condition. All
remaining configurations are compared. Final-budget success is secondary:

| Configuration | Steps | Floor | Reachable within cap | ACS2 final ± SE | ACS2ER final ± SE | Verdict | Train steps/CPU-s ≈ ACS2 / ER |
|---|---|---|---|---|---|---|---|
| bitflip8_c8_full | 1000000 | 0.0270763 | 1.0000000 | 0.0073303 ± 0.0009888 | 0.0072388 ± 0.0007424 | floor_baselines_retain_for_successors | 1515853 / 403656 |
| handeye4_c50_p4 | 10000000 | 0.1203966 | 1.0000000 | 0.4747396 ± 0.0284969 | 0.4115885 ± 0.0299420 | compare | 57099 / 9481 |
| maze7_c10_full | 10000000 | 0.1018896 | 1.0000000 | 0.2920238 ± 0.0109073 | 0.1767857 ± 0.0068345 | compare | 41418 / 10233 |
| handeye4_c50_full | 10000000 | 0.1319616 | 1.0000000 | 0.3738997 ± 0.0195017 | 0.2931055 ± 0.0164063 | compare | 49201 / 9052 |
| maze6_c10_full | 10000000 | 0.1026444 | 1.0000000 | 0.2911787 ± 0.0071204 | 0.1760511 ± 0.0067531 | compare | 45591 / 11718 |
| maze6_c10_p4 | 10000000 | 0.0936023 | 1.0000000 | 0.5204861 ± 0.0221299 | 0.4711806 ± 0.0190932 | compare | 102650 / 14410 |
| handeye5_c50_full | 2000000 | 0.0816729 | 1.0000000 | 0.2314667 ± 0.0098668 | 0.1719050 ± 0.0069123 | compare | 19053 / 3923 |
| maze4_c5_p4 | 10000000 | 0.0981213 | 1.0000000 | 0.7504808 ± 0.0128527 | 0.7091346 ± 0.0204435 | compare | 154858 / 23454 |
| maze4_c5_full | 10000000 | 0.0864563 | 0.9971510 | 0.3098291 ± 0.0079370 | 0.2399573 ± 0.0058747 | compare | 80143 / 20156 |
| taxi_c200_full | 10000000 | 0.0467332 | 1.0000000 | 0.0000000 ± 0.0000000 | 0.0000000 ± 0.0000000 | floor_baselines_retain_for_successors | 950352 / 206112 |

Throughput is the mean of per-run ratios on **AMD EPYC 9554 64-Core Processor**,
`lem-cpu-normal`, one CPU per run. Training/evaluation CPU attribution estimates 20 ms
schedstat samples aligned to runner wall intervals; total process CPU and peak RSS come
from wait4. Shared-host load and timing alignment limit cost comparisons. BitFlipping8
uses its fixed evaluation sample; between-seed intervals exclude that sample uncertainty.
The full pointwise statistics, paired seed scores, resource counters and attempt audit
are produced by `experiments/baseline-pilot/analyze_grid.py`.

Points are 1k, 3k, 10k, 30k, 100k, 300k, 1M, 2M, 5M, 10M, truncated at the listed
budget. The restricted pools in CLI row:column coordinates are Maze4
`2:5,5:5,6:3,6:4`, Maze6 `3:1,3:6,4:3,7:7`, and HandEye4 `0:0,0:2,2:3,3:1`.
Other pools are full. Pool selection was fixed without outcomes. HandEye row encoding
uses x,y; preserve the runner's CLI conversion when reusing these pools.

All 667 attempts are retained: 400 complete selections, six lease-refused starts,
260 zero-CPU cancellations and one nine-row incomplete attempt stopped by an operational
watchdog error. The complete replacement agrees on all 405 shared learning fields.
No measurement binary was changed. Allocated cost was 161,965 CPU-seconds for the grid
plus 7,905 for the pilot: **47.186111 CPU-hours**, below 200. No active reservation remains.
Operations are independently versioned; the final launcher selects the exact Slurm array
element, retains its allocation response and enforces node-side checks. Future comparisons
must preserve these scientific configurations and report floor cases, finite budgets and
all attempts; a flat observed interval does not establish a learning ceiling.

## Trajectory storage and relabeling

`acs2-trajectory` depends only on `acs2-core`. It owns storage, selection, scoring,
sampling and exact composition, without learning, task construction or output policy.
HER and future TU/VCP agents live in `acs2-agents` and are constructed by
`acs2-measure`. Benchmarks also construct ACS2/ACS2ER from that package. There is no
dependency cycle: trajectory storage and core/environment packages never depend on
agents or measurement. Nothing changes `Configuration`, `ReplaySample`, agent descriptions,
checkpoint identities or codecs.

### Raw history, identifiers and capacity

`TrajectoryStore<S,G>` stores whole `StoredEpisode`s: the environment's `GoalStart`
(observation, achieved goal, desired goal), then each action and unmodified `GoalStep`
(observation, achieved goal, terminal-state and time-limit flags). It never stores an
authoritative reward, terminated/truncated flag, done bit or joined perception.
`begin_episode` registers the desired goal immediately, including the current episode;
`insert` registers it for callers that built an `Episode` separately. Candidates are
unique desired goals in symbol order and survive eviction. No constructor accepts the
runner's real-goal pool. Achieved goals, including s_0, come from the environment.

Capacity is a positive, strict limit in environment steps. Insertion evicts the oldest
whole episodes until retained steps plus the new episode fit. Every retained episode
keeps its full prefix, so counterfactual admissibility stays exact. After capacity has
first forced eviction, with episode lengths at most L, occupancy is greater than
capacity minus L and at most capacity. An episode exceeding capacity returns
`StoreError::EpisodeTooLong` and does not evict history; a future agent must configure
capacity at least as large as its environment cap. Empty episodes are rejected.
Identifiers monotonically increase on successful insertion and never get reused;
evicted identifiers cannot resolve. Episode payloads are immutable through the store.
The caller records exactly one complete environment episode before insertion; the
measurement boundary enforces completion. `Episode` refuses steps after a raw terminal
or time-limit flag, but cannot independently infer goal termination without an objective.

`logical_bytes` counts the inline store header, retained episode headers and starts,
step payloads and persistent candidate-goal payloads. Unused capacity and allocator
metadata are excluded. The agent reports this through `trajectory_logical_bytes`,
separately from replay samples and population sizes. Candidate storage can grow after
the step buffer fills, so the step bound is not a bound on all logical bytes.

### One objective, one goal and three meanings of admissibility

`GoalEvaluator` supplies scoring and reach predicates. `ObjectiveEvaluator` calls
`GoalStep::outcome` and `GoalObjective::is_reached`; `MeasuredGoalEvaluator` calls
`MeasuredEnvironment::relabel` and its task-owned `goal_reached` predicate. Thus reward
and termination use exactly the same task objective as collection. No observation
comparison or reward scheme is copied into this crate. `build_sample` joins the same
goal to s_t and s_(t+1), preserves action and derives done with
`TruncationMode::is_terminal`. Negative and non-finite rewards return explicit errors.
There is no relabeling-specific done override or pyalcs reward mode.

Termination is objective reach or a goal-independent terminal state. Truncation is a
time-limit flag on that step without termination. Reaching the new goal on the cap step
therefore terminates; missing it truncates. In `Bootstrap`, truncation does not make
`done` true. Ending the original episode on its own goal supplies no extra ending flag
under another goal: the last relabeled step can be neither terminated nor truncated.
If original success occurs exactly on the cap, however, the raw time-limit flag is
true: under a different unreached goal that last step truncates. The statement that
an original-goal ending always becomes a cut needs this exception; the task's
`GoalStep::outcome` formula is authoritative. The cap/cut test checks both cases.

States are s_0 through s_T; transition t moves s_t to s_(t+1). Strategies are:

- `Original`: the episode's desired goal.
- `Final`: ach(s_T).
- `Future`: uniformly weighted state indices t+1 through T.
- `Episode`: uniformly weighted state indices 1 through T, excluding s_0.
- `UniformReal`: uniform over desired goals observed by this agent at draw time.

Repeated achieved goals keep their state-index multiplicities; they are not made
uniform over unique goals. `GoalDistribution` exposes exact integer weights, their
normalized probabilities, source and admitted counts, and a draw using injected RNG.
Choices have deterministic symbol order. The optional candidate-set filter composes
with every rule, removes goals outside the observed desired set before objective
queries, and renormalizes the remaining index weights.

`EveryTransition` admits every (t,g). `FromNonGoalState` requires that g is not reached
at s_t. `CounterfactualEpisode` requires that g is reached at none of s_0 through s_t;
it includes the transition arriving at the first reached state. Reach means the
objective predicate, which need not be equality. The latter two rules are subsets of
the preceding rule. Original-goal samples from valid collected task episodes pass all
three. `GoalFacts` reports reach at the current state and whether the counterfactual
end has already occurred, including when s_0 reached the new goal.

`relabel_episode` returns indexed samples under one goal and rule. The counterfactual
rule returns exactly the prefix ending on first reach, or no samples for an already
reached start. The end of a non-empty result is `Terminated`, `Truncated` or `Cut`,
read from its last sample. A result without samples ends as `AlreadyReachedAtStart`
under the counterfactual rule and as `NoAdmissibleTransition` under the non-goal rule —
for example under the cell of a HandEye block that never moves — so it cannot be read
as a cut, terminated or truncated episode; every-transition never returns an empty
result. A cut supplies no invented continuation. The less restrictive rules
deliberately retain their different semantics; the non-goal rule can leave gaps, so
indices are kept instead of pretending they form a feasible contiguous episode.

### Drawing, provenance, composition and cost

`SamplerConfiguration` is separate from every existing agent configuration. For each
requested draw, `Sampler` selects a transition uniformly over retained steps, with
replacement, then an independent Bernoulli coin requests relabeling in the configured
proportion. Proportions zero and one skip the coin. `Original` always uses the original
route. Every other strategy draws from its exact restricted distribution. An empty
admissible distribution falls back to this transition's original goal and increments
fallback counters. The transition is not redrawn and the requested number of samples
does not change. Drawing a positive count from empty history returns `EmptyStore`;
zero draws return an empty vector. ACS2ER draws without replacement within its small
batch; both have uniform transition marginals, but their batch covariances differ.

Each `DrawnSample` carries episode identifier, transition index, goal, scored sample,
raw derived outcome, objective cost by purpose and provenance. Provenance names original
versus relabeled route, effective and requested strategy, current-state reach, occurrence
after the counterfactual end, done, membership outside candidates, and fallback.
A successful relabeling remains relabeled even if its goal equals the original goal.
Fallbacks and non-relabeling coin outcomes are original. The future HER agent can use this route to
restrict goal-independent ALP, quality and rule creation to original samples while
updating values on relabeled samples. The HER values variants apply this route-dependent policy through `acs2-agents`.

Cumulative `ReplayCounters` keep one `RouteCounters` per route — draws, the four flags
(reached at s_t, after the counterfactual end, done, outside candidates) and the sum of
rewards — next to fallbacks, strategy counts, failed calls and the cost by purpose.
`pooled()` adds the routes and reproduces the earlier pooled counts exactly;
`given_route()` returns the shares and mean reward among one route's own draws, or none
for a route without draws. At relabel proportion one the original route holds the
fallbacks only. A `draw` call that fails on any of its samples returns the error and
records none of that call's draws, flags, strategies or fallbacks; the objective work it
performed, including its earlier samples and the failed scoring, is added to the cost,
and `failed_draws` grows by one. Callers must abort that invalid replay operation rather
than retry silently.

### Objective cost by purpose

Objective cost counts direct public reward and reach evaluations made by this layer;
internal work inside an arbitrary objective is not instrumented. Every counted call has
exactly one purpose. `CostByPurpose` carries the split in each drawn sample, goal
distribution and relabeled episode and in the cumulative counters; the exact
composition reports the expected calls of a draw for each purpose, and the diagnostics
payload serializes the counters' split:

- *Scoring* computes the drawn sample's reward and termination: one reward call and,
  unless the raw terminal-state flag already ends the step, one reach call.
- *Selection* is the reach calls whose results the admissibility rule reads to decide
  which goals may be drawn. `goal_facts` evaluates a goal at s_t first and then scans
  s_0, s_1, … until the first reach; `FactQueries` counts the two parts. The non-goal
  rule reads the s_t call, the counterfactual rule reads both, every-transition reads
  none (`Admissibility::attribute`). A fallback's empty attempt is attributed the same
  way: its rule read those calls before finding nothing to draw.
- *Provenance* is every other call, made only to fill diagnostic flags: the facts a rule
  does not read, and the original goal's facts on every original-route draw. In a valid
  task episode those cost 1 + t reach calls; they are never selection, so a draw at
  proportion zero — the HER agent's original-only replay control — costs scoring and provenance only. In `relabel_episode`, calls the
  rule does not read count as provenance although that function returns no flags.

For the same draws the three parts sum to the earlier pooled objective-call totals. The distribution
computes facts once per unique proposed goal, sharing them across duplicate state
indices; this also defines the reference sampler's cost. No rejection loop has an
unbounded query cost. Randomness enters only through the supplied `RandomSource`;
thesis callers reserve ChaCha stream **7** for this sampler, leaving streams 1–6
unchanged.

### Exact composition by route

`episode_composition` computes expected shares under uniform transition drawing,
including a supplied relabel proportion, candidate filter and original fallback,
without any RNG. Its pooled values — admissible source mass, empty-distribution
transition share, fallback share, both problematic-goal flags, done, outside-candidate
share, mean reward and expected reward and reach evaluations of a draw — are accumulated
exactly as before the purpose/route split. `original` and `relabeled` are `RouteComposition`s of joint
expectations per draw: the route's share and, for example, P(relabeled ∧ done) and
E[reward · 1{relabeled}]. Joint values add across transitions and episodes, and the two
routes reproduce the pooled values up to rounding. `given_route` divides by the route
share, which gives the composition of that route's draws alone; an aggregate over
episodes therefore adds joint values and divides once instead of averaging per-episode
ratios. Expected evaluations per draw are reported for scoring, selection and provenance
next to the reward/reach totals. The separate `analysis_cost` counts the actual work of
computing this diagnostic — per-goal reach histories and the scoring of each weighted
choice. It is the cost of the measurement rather than of replay and has no purpose split.

`GoalAgent::replay_diagnostics` defaults to absent for ACS2 and ACS2ER. The runner emits
this optional payload at every existing evaluation point, without agent-specific
measurement branches. Rows advance to schema **3**; schema-2 archived baselines remain
unchanged. `acs2-measure::trajectory::replay_diagnostics` serializes the pooled counters
under their original schema field names, `objective_evaluations_by_purpose` (reward, reach and total
calls for scoring, selection and provenance) and `routes` (per route: draws, the four
flags, `reward_sum` and `mean_reward`, null without draws). A recording-only test agent
passes `assert_evaluation_read_only`, including store, policy RNG, sampler RNG and
diagnostics in its snapshot. The later HER adapter consumes the same diagnostics contract.

### Rejected designs and executable evidence

Relabeling at storage time multiplies history entries and confounds goal selection
with the retained environment window. Storing finished samples makes derived reward
and endings authoritative and loses termination/truncation information. Deriving
achieved goals from observations confuses MazeF3's perceptual twins and hidden blocks.
Single-step eviction without retained prefixes loses exact counterfactual semantics;
retaining those prefixes can exceed a step payload bound. Whole episodes trade at most
one episode's occupancy for simple exact semantics. Redrawing an ineligible transition
would bias transition marginals; dropping it would change update volume. Goal lists
from the runner would reveal unobserved real goals to TU. A second learning agent or
checkpoint format is outside the storage and relabeling layer.

`acs2-trajectory/tests/contracts.rs` checks independent admissible enumeration on every
four-bit transition under all goals/strategies/rules/filters, a stationary HandEye
block, and a maze that leaves and returns, including the selection and provenance cost
each distribution attributes. On the same episodes it compares every `relabel_episode`
result — admitted transitions, end status and cost by purpose — with an independent
model, and pins the empty non-goal relabeling under the stationary block's cell. It
checks a non-equality objective with non-1000 reward, MazeF3 twins, cap and cut flags,
non-negative reward enforcement, identical goal suffixes, raw achieved goals,
FIFO/identifier/candidate invariants, weighted duplicates, fixed-seed goal and
transition frequencies, independent relabel share, fallback volume and route
provenance. For every strategy, rule and filter at proportions 0, 0.6 and 1, each drawn
sample's flags, reward and cost by purpose are compared with an independent
enumeration, and the cumulative counters — routes, their conditional means, fallbacks,
strategies and costs — with a recount of the drawn samples. Every field of the exact
composition — pooled values, both routes, their conditional means and the three
purposes — is compared with an independent enumeration on three episodes, every
strategy, rule and filter, proportions 0, 0.3 and 1 and both truncation modes. A draw
call failing on a later sample is checked to leave its draws out of the counters while
counting their objective work, and direct objective costs are compared with counted
calls. `acs2-measure/tests/trajectory.rs` compares samples bit for bit and in order to
actual ACS2ER memory through `TrainingEnvironment`, in both truncation modes on Maze4,
HandEye4 and Taxi, checks research-family rewards, exercises schema-3 diagnostics with
read-only evaluation and maps every counter to its own key in the diagnostics payload.
The probe's own tests map every composition field to its row key and aggregate routes
as step-weighted joint quantities. Baseline regression, mutation results and
random-policy composition are recorded with the composition measurement below.

### Random-policy composition before replay agents

The probe uses all ten registered pilot configurations, seeds 42–61, and the
first complete episode meeting 20,000 environment steps in each run. All 200 runs
completed: **4,003,305 steps, 372,187 episodes**, about **154 seconds** in total on
this laptop. Measurement source is clean `a86b7db2d80f04a9aac0693bd871b7ca8d8f6785`;
the registered pilot plan hash and streams are repeated in every row. Actions are
uniform from stream 1, environment resets use stream 2, and restricted-goal draws
use stream 4. No learning or random diagnostic sampling occurs. The fix round re-ran
the probe from clean `cd950fc805e6f99f86fbfe5dceb1e735955ec4f7` in about **156
seconds**. Its rows advance to schema **2**, which adds the purposes and the routes;
every field the original schema-1 rows carried is bit-identical in all 4,800 rows.

Each completed episode is analyzed before the next reset against desired goals
observed up to that completion. Aggregation weights episodes by their step counts,
then averages the resulting per-seed shares equally over 20 seeds. This describes a
uniform transition draw over the collected first 20k steps, rather than the final
10k buffer alone. Relabel request proportion is one; an empty distribution falls
back to the original goal, so final sample shares include fallback; the route values
separate them. A route-only share is, per seed, the ratio of the step-weighted joint
quantity to the step-weighted route share, never an average of per-episode ratios;
across seeds it is the mean and SE of those per-seed ratios, over the seeds in which
the route has draws. Mean ± SE uses sample variance across seeds, without treating
transitions as independent replicas.

The complete output is 4,800 raw seed rows and 240 configuration/strategy/rule/filter
summary cells. It includes final, future, episode and uniform real, all three rules,
both filter settings, admissible source mass, both problematic-goal shares, done,
outside-candidate share, empty-distribution share, mean reward and expected objective
evaluations per draw, split into scoring, selection and provenance, and the same
composition for each route. The summary script checks that the routes reproduce the
pooled values, the purposes the totals, and that original goals are never already
reached, past their end or outside the candidates. Raw output, summaries and the
report stay outside the checkout.

Key values below are **percentages**, except reward and objective evaluations. These
are `Future`, `EveryTransition`, without the candidate filter; admissible mass is
100% and empty-distribution share is zero for each.

| Configuration | Already reached % ± SE | After counterfactual end % ± SE | Done % ± SE | Outside candidates % ± SE | Mean reward ± SE | Objective evaluations/draw ± SE | Scoring + selection/draw | Provenance/draw ± SE |
|---|---|---|---|---|---|---|---|---|
| maze4_c5_full | 34.780 ± 0.085 | 44.224 ± 0.093 | 65.661 ± 0.050 | 0.630 ± 0.021 | 656.612 ± 0.500 | 5.769 ± 0.007 | 2.000 | 3.769 ± 0.007 |
| maze4_c5_p4 | 35.048 ± 0.062 | 44.414 ± 0.069 | 65.881 ± 0.045 | 85.703 ± 0.103 | 658.813 ± 0.450 | 5.748 ± 0.004 | 2.000 | 3.748 ± 0.004 |
| maze6_c10_full | 30.112 ± 0.076 | 45.610 ± 0.089 | 51.048 ± 0.055 | 1.752 ± 0.056 | 510.477 ± 0.551 | 10.882 ± 0.017 | 2.000 | 8.882 ± 0.017 |
| maze6_c10_p4 | 30.072 ± 0.093 | 45.739 ± 0.090 | 50.971 ± 0.073 | 89.439 ± 0.093 | 509.712 ± 0.733 | 10.881 ± 0.020 | 2.000 | 8.881 ± 0.020 |
| handeye4_c50_full | 86.393 ± 0.205 | 89.155 ± 0.151 | 88.076 ± 0.191 | 3.809 ± 0.221 | 880.757 ± 1.912 | 11.214 ± 0.185 | 2.000 | 9.214 ± 0.185 |
| handeye4_c50_p4 | 85.946 ± 0.232 | 88.903 ± 0.182 | 87.641 ± 0.210 | 78.601 ± 0.441 | 876.406 ± 2.103 | 11.520 ± 0.281 | 2.000 | 9.520 ± 0.281 |
| taxi_c200_full | 89.333 ± 0.379 | 92.641 ± 0.297 | 89.570 ± 0.372 | 19.360 ± 0.740 | 895.703 ± 3.723 | 23.417 ± 0.916 | 2.000 | 21.417 ± 0.916 |
| bitflip8_c8_full | 3.302 ± 0.018 | 10.543 ± 0.065 | 36.477 ± 0.015 | 9.927 ± 0.100 | 364.767 ± 0.147 | 15.427 ± 0.008 | 2.000 | 13.427 ± 0.008 |
| handeye5_c50_full | 88.094 ± 0.256 | 90.553 ± 0.200 | 89.552 ± 0.233 | 6.053 ± 0.319 | 895.520 ± 2.331 | 10.048 ± 0.255 | 2.000 | 8.048 ± 0.255 |
| maze7_c10_full | 31.047 ± 0.096 | 46.940 ± 0.101 | 51.692 ± 0.067 | 1.642 ± 0.065 | 516.915 ± 0.668 | 10.605 ± 0.021 | 2.000 | 8.605 ± 0.021 |

Scoring takes exactly two calls per draw, because no research task sets the raw
terminal-state flag, and the every-transition rule reads no fact. The remaining 65–91%
of these calls only fill provenance flags: the reach checks of each proposed goal at
s_t and in the earlier states, which this rule never reads. Read as the cost of
choosing HER's goals, the total column overstates it by up to an order of magnitude
(23.4 calls against 2 on Taxi). A draw at proportion zero, the HER agent's original-only replay control,
selects nothing: it costs the scoring pair and 1 + t provenance calls for the original
goal's flags.

The non-goal rule zeros already-reached shares, but does not remove all transitions
after an earlier reach. For unfiltered future:

| Configuration | Non-goal: after-end % ± SE | Non-goal: empty/fallback % ± SE | Counterfactual: empty/fallback % ± SE |
|---|---|---|---|
| maze4_c5_full | 11.384 ± 0.067 | 19.463 ± 0.103 | 27.710 ± 0.119 |
| maze4_c5_p4 | 11.293 ± 0.066 | 19.707 ± 0.076 | 27.916 ± 0.078 |
| handeye4_c50_full | 4.070 ± 0.135 | 77.819 ± 0.291 | 80.032 ± 0.254 |
| taxi_c200_full | 7.047 ± 0.401 | 70.678 ± 1.097 | 76.740 ± 0.883 |

Where these rules fall back, the pooled shares mix original-goal fallbacks with
relabeled draws. The composition of the relabeled draws alone, for unfiltered future,
with the pooled mean reward repeated for comparison; the two cost columns are per draw
over all draws, fallbacks included:

| Configuration | Rule | Relabeled % ± SE | After end % ± SE | Done % ± SE | Outside candidates % ± SE | Mean reward ± SE | Pooled mean reward ± SE | Scoring + selection/draw ± SE | Provenance/draw ± SE |
|---|---|---|---|---|---|---|---|---|---|
| maze4_c5_full | non-goal | 80.537 ± 0.103 | 14.135 ± 0.082 | 46.120 ± 0.040 | 0.616 ± 0.028 | 461.199 ± 0.404 | 371.435 ± 0.459 | 3.958 ± 0.002 | 2.579 ± 0.002 |
| maze4_c5_full | counterfactual | 72.290 ± 0.119 | 0 | 42.371 ± 0.037 | 0.602 ± 0.029 | 423.712 ± 0.374 | 306.294 ± 0.389 | 5.769 ± 0.007 | 1.099 ± 0.005 |
| maze4_c5_p4 | non-goal | 80.293 ± 0.076 | 14.064 ± 0.079 | 46.151 ± 0.049 | 82.748 ± 0.121 | 461.514 ± 0.491 | 370.562 ± 0.430 | 3.951 ± 0.001 | 2.571 ± 0.002 |
| maze4_c5_p4 | counterfactual | 72.084 ± 0.078 | 0 | 42.429 ± 0.038 | 82.102 ± 0.125 | 424.286 ± 0.381 | 305.837 ± 0.244 | 5.748 ± 0.004 | 1.103 ± 0.003 |
| handeye4_c50_full | non-goal | 22.181 ± 0.291 | 18.306 ± 0.495 | 12.134 ± 0.132 | 3.304 ± 0.334 | 121.344 ± 1.315 | 26.887 ± 0.371 | 3.581 ± 0.011 | 28.968 ± 0.130 |
| handeye4_c50_full | counterfactual | 19.968 ± 0.254 | 0 | 9.641 ± 0.101 | 3.153 ± 0.352 | 96.413 ± 1.013 | 19.225 ± 0.220 | 11.214 ± 0.185 | 21.859 ± 0.056 |
| taxi_c200_full | non-goal | 29.322 ± 1.097 | 23.857 ± 1.065 | 2.665 ± 0.063 | 69.902 ± 1.235 | 26.652 ± 0.633 | 7.808 ± 0.319 | 3.350 ± 0.013 | 96.751 ± 0.395 |
| taxi_c200_full | counterfactual | 23.260 ± 0.883 | 0 | 1.197 ± 0.023 | 72.784 ± 1.265 | 11.974 ± 0.231 | 2.767 ± 0.089 | 23.417 ± 0.916 | 83.383 ± 0.744 |

Both rules leave no relabeled draw already reached at its start. No fallback draw is
done in any of the 240 cells: the transition reaching the original goal always has
that goal among its admissible choices, so it never falls back. Pooled done
and mean reward are therefore close to the relabeled values times the relabeled share —
about a fifth of them on full HandEye4 under the counterfactual rule. On Taxi 70–73% of
the relabeled goals lie outside the candidates; the passenger in the taxi is the only
achieved goal that is never a desired one. Where fallbacks dominate, provenance
dominates the cost: 76.7% of Taxi's counterfactual draws scan the original goal's
history for its flags, 83.4 of 106.8 calls per draw.

The counterfactual rule zeros both problematic-goal shares for every configuration
and strategy; the candidate filter zeros outside-candidate shares. Neither changes
draw volume because empty distributions produce original fallback. Uniform real has
zero outside-candidate and empty-distribution shares under every rule: the valid
original goal remains a candidate. Under every-transition, its already-reached share
is 3.700 ± 0.001% on full Maze4, 6.203 ± 0.017% on full HandEye4, and
21.395 ± 0.175% on Taxi; restricting goals to real ones alone does not exclude
already-reached goals.

Outside **observed candidates** is different from outside the runner's fixed real
pool. In early episodes, even a full-pool task has achieved goals the agent has not
yet received as desired goals. This explains positive full-pool Maze/HandEye/BitFlipping
entries without leaking the pool into the store. Taxi additionally achieves passenger
location 4, in the taxi, which is never a desired delivery goal.

The earlier goal-conditioning comparison used epsilon-greedy ACS2 trajectories and five seeds, whereas
this probe uses uniformly random actions and twenty seeds. For future, Maze4 full
has 34.780 ± 0.085% already reached and 65.661 ± 0.050% done, versus 27–29% and
about 62% in that comparison; the restricted pool has 85.703 ± 0.103% outside candidates, versus
79–84% outside its fixed pool. Full HandEye4 has 86.393 ± 0.205% already reached
and 88.076 ± 0.191% done, versus 92–94% and 93–95%. Different action mixtures
and revisit/block-motion behavior alter achieved-goal multiplicities, and online
candidate discovery adds an early membership difference. Lower HandEye triviality is
consistent with more transport under random actions; this comparison does not identify
a causal learning mechanism or predict HER performance. The earlier probe's known storage-window
confound remains; it is not repaired retroactively by these composition numbers.

### Mutation and baseline acceptance evidence

Ten mutations were applied individually, compiled, and caused the named contract test
to fail: reward forced to one; done forced false; cap copied directly into truncation;
future including s_t; missing achieved goal at s_0; counterfactual using only current
non-goal state; different goal on next perception; an achieved goal inserted into
candidates; dropping fallback draws; and removing the negative-reward guard. Every
source file was restored and the unmutated tests passed afterwards. The harness and
individual failure logs are outside the checkout.

Reference comparison uses `af3ce49`: the pre-change `c06b92c` source is identical in
acs2-core, acs2-envs and acs2-measure, confirmed by an empty Git diff. Seed 42 on
Maze4 cap 5 with its four goals, full HandEye4 cap 50 and full Taxi cap 200, both
ACS2 and ACS2ER, at points 100/500/1000, produces **18 identical rows in 756 compared
top-level fields**, including complete nested value diagnostics and every population,
replay, update, match and success field. Only schema, optional diagnostics, build/host
metadata and wall times are excluded. No learning path changes.

The fix round applied the review's three mutations one at a time — the already-reached
and after-end shares swapped in `episode_composition`, the attempt probability reported
as the relabeled share, and the two counters swapped where the sampler records a draw
(now `RouteCounters::record`) — and sixteen of its own: the non-goal rule reading the
earlier states, original-route facts charged to selection, fallbacks counted on the
relabeled route, a route's done taken from the outside flag, composition selection
taken from provenance, payload purposes and probe routes swapped, a failed call keeping
its earlier draws or dropping their work, an empty relabeling ending as `Cut`, a route
mean left undivided or off by one, scoring without its reach call, and three checks
removed from the summary script. Each compiled and failed at least one named test; the
sources were restored and checked byte for byte.

Drawing is unchanged by the fix round. On stored random-policy history of five research
configurations (capacity 1,000, with eviction), 240 sampler configurations each — every
strategy, rule and filter, proportions 0, 0.3, 0.8 and 1, both truncation modes —
reproduce `360f6e5` exactly: 97,200 draws with their transitions, goals, samples,
provenance flags and total costs, the random-word position after each of 6,000 calls,
and 1,200 counter totals. 45,000 goal distributions and 26,280 episode compositions are
identical as well; only 38 empty non-goal relabelings change their end from `Cut` to
`NoAdmissibleTransition`. The re-run probe reproduces every original composition field bit for bit.
The baseline regression above, repeated at `cd950fc` against a fresh `360f6e5` build
and against the archived pre-fix measurement rows, gives **18 identical rows in 792 compared
fields**, schema 3 and the null replay diagnostics included.

Acceptance gates at `4f983bf` after the fix round: **243 Rust tests** (237 at the
initial storage/relabeling acceptance, 211 before it), including MPX reach regressions;
tools Python **47**, baseline oracles **5**, unchanged pilot tests **20**, composition
analysis tests **13** (6 at the initial storage/relabeling acceptance). The
benchmark builds and P9's first seven columns match all five
archived rows byte for byte. A release clean includes acs2-trajectory before Clippy;
there are **22 warnings in older files, zero in the trajectory code**. Build provenance also
watches the new trajectory source directory, so editing only that dependency cannot
leave a previously clean build label cached. Protected source,
configuration, checkpoint, multiplexer, archived reports and pilot files remain
unchanged.

Reproduce the composition and its summary without writing results into a checkout:

```bash
cargo run --release -p acs2-measure --example trajectory_composition -- --out <outside-checkout>/composition-raw.jsonl
python3 -B experiments/relabeling-composition/summarize.py <outside-checkout>/composition-raw.jsonl --out <outside-checkout>
```

The summary script reads schema-2 rows only; the original schema-1 output stays archived
outside the checkout.

## Start-goal pair holdout

The main maze protocol is **`maze-pairs-v1`**, registered and pushed before any
learning under it in `eef356cfe050f5e11502e7a1e9a4a229bda29de3`.
[`pair-protocol.json`](../experiments/maze-baselines/pair-protocol.json) contains
every pair; [`register_pairs.py`](../experiments/maze-baselines/register_pairs.py)
reconstructs the registration using only the reference geometry and exact
integer absorbing-state random-policy calculation. The reference geometry is
unmodified pyalcs commit `79d9f862e35385ba6fbad3a75415c96b9b116500`.

For each goal in row/column order, rank every other walkable start by shortest
eight-action distance, row and column. Split ranks into three balanced contiguous
strata, giving remainders to earlier strata. Within a stratum make
`max(1, floor((size+2)/5))` balanced contiguous segments. Segment endpoints enter
validation/test, with their order alternating by goal-index plus stratum-index
plus segment-index parity; interiors enter training. Sort starts within each
goal by row/column. No seed or learning result enters this rule.

Every goal must have at least three starts in each block, including one from
each distance-rank stratum and two distinct distances; every maze block must
have at least forty pairs. The disjoint union is all ordered distinct walkable
pairs, including the original `9` landmark. The rounded proportions are near
60/20/20; exact proportions and counts are registered explicitly.

| Maze | Cap | Training pairs | Validation pairs | Test pairs | Training/validation/test proportions |
|---|---:|---:|---:|---:|---|
| Maze4 | 5 | 378 | 162 | 162 | 7/13, 3/13, 3/13 |
| Maze5 | 8 | 888 | 222 | 222 | 2/3, 1/6, 1/6 |
| Maze6 | 10 | 888 | 222 | 222 | 2/3, 1/6, 1/6 |
| Maze7 | 10 | 828 | 216 | 216 | 23/35, 6/35, 6/35 |
| Woods14 | 18 | 228 | 57 | 57 | 2/3, 1/6, 1/6 |
| MazeMA | 9 | 120 | 45 | 45 | 4/7, 3/14, 3/14 |

Caps are unchanged from the goal registration. Maze4 has two explicit six-step
pairs beyond its legacy cap five: `(6,6)->(1,1)` and `(1,1)->(6,6)`, both in
validation. Its validation ceiling is 160/162; other blocks' ceilings are one.
Each block has its own exact random floor below 0.20. Test floors are respectively
0.07961, 0.07676, 0.10023, 0.09960, 0.13635 and 0.11893.

Training draws a uniform goal from all walkable cells, then a uniform start from
that goal's registered training starts. Every goal has the same number of starts
in a block, so training is also uniform over training pairs. Both agents share
this boundary and random-stream law. The agent receives all goal identifiers
and training resets; the measurement layer retains validation/test pair sets.
A held-out pair is an episode-start holdout: training trajectories may visit its
start and traverse transitions also present in evaluation. It does not hold out
transitions or guarantee generalization to an unseen goal or maze.

Evaluation is read-only and exhaustive, with exact equal pair weights in each
of the three blocks. Schema 5 adds goal-conditioned knowledge; schemas 2–4 remain
readable through [`grid/row_schema.py`](../experiments/grid/row_schema.py). The
full-pool learning regression remains eighteen rows against the archived oracle,
with every original learning/evaluation field preserved. Neither learner nor
core configuration, replay sample, checkpoint identity or codec changes.
The budget rule was registered before pair-protocol learning:
`2M * ceil(eight-action graph diameter / 10)` interactions, equal for both
agents: 2M on five mazes, 4M on Woods14. This is a measurement horizon and
makes no convergence claim.

## Goal holdout diagnostics

The unchanged auxiliary protocol **`maze-goals-v1`** is in
[`protocol.json`](../experiments/maze-baselines/protocol.json), preregistered in
`15ed86132b27cde4658f2581d95ead27f481ad68`. Its SHA-256 remains
`7baac478cbf6f7d4c2ab86d2784ce63c60399817fc22f8d20cee2bddcb9b8eff`.
It partitions goals by their integer distance sum, with every other walkable
cell eligible as a start. Training/validation/test goal counts are 15/6/6,
23/7/7, 23/7/7, 24/6/6, 13/3/3 and 9/3/3 in the six-maze order above.
There will be no twenty-seed grid for this protocol in the current scope.
Its earlier proposal is superseded and the submission tools reject that stage.

The diagnostic runs used clean measurement commit
`4eecd194869680e44797228623dd9983849a4551`: both agents, seeds 42–46,
checkpoints 1k/10k/100k/200k interactions, all six mazes and their registered
caps. At 200k, across-seed mean success was:

| Maze | ACS2 training/validation/test | ACS2ER training/validation/test | Test random floor |
|---|---|---|---:|
| Maze4 | 0.3503 / 0.0641 / 0.0397 | 0.3097 / 0.0410 / 0.1128 | 0.08577 |
| Maze5 | 0.2094 / 0.0317 / 0.0929 | 0.2184 / 0.0437 / 0.0810 | 0.08857 |
| Maze6 | 0.2447 / 0.0254 / 0.0635 | 0.2459 / 0.0675 / 0.0532 | 0.11197 |
| Maze7 | 0.2576 / 0.0352 / 0.0352 | 0.2321 / 0.0800 / 0.0486 | 0.09362 |
| Woods14 | 0.2581 / 0.1778 / 0.1259 | 0.1889 / 0.1741 / 0.0741 | 0.11584 |
| MazeMA | 0.3238 / 0.1000 / 0.1476 | 0.3317 / 0.1476 / 0.2048 | 0.14807 |

Transfer was weak and inconsistent compared with training improvement; these
five-seed point means are not a universal proof of absence of transfer. Some
held-out means exceed their floors, including MazeMA ACS2ER. The separate
seed-42 cluster cost pilot evaluated through 10M interactions at
1k/3k/10k/30k/100k/200k/300k/1M/2M/4M/5M/10M. At 10M its Maze4 ACS2 test
success was 0.0256 against floor 0.08577; ACS2ER was 0.1731. One seed cannot
establish a performance ceiling or an agent ranking.

On the non-learning composition probe, seeds 42–46 and 10k interactions per
maze, unfiltered achieved-goal strategies selected 31–46% of goals outside the
fixed training set. This would give HER access to held-out desired goals while
TU's fixed training-goal candidate set could not select them. Pair holdout
keeps all goals in training and removes that goal-exposure imbalance. Together
with poor transfer diagnostics, this motivated the preapproved alternative.
The original geometry, goal pools, local data and cost-pilot data remain archived.

## Goal-conditioned anticipation knowledge

Every maze measurement row reports `knowledge`, the share of `(transition, goal)`
cases correctly anticipated by at least one classifier with quality strictly
above `theta_r`, using the core's existing `anticipation_fraction`. Enumerate all
walkable transitions of the multi-goal maze, including departures from the
original landmark `9`, exclude wall bumps, join every walkable goal to both
sides, and exclude transitions starting at their own goal. The denominator is
transition-count times `(goal-count - 1)`; this secondary metric is shared across
blocks and is independent of the pair split and episode cap. Rows record it as
`knowledge_transition_goal_pairs`. Other task types and unevaluated control
runs use null until they provide a knowledge universe.

Knowledge runs outside training timers and match counters, consumes no random
stream, and takes immutable population access. Exhaustive populations score one,
empty populations and quality exactly at the threshold score zero, goal-specific
classifiers count only under their matching goal, and an independent geometry
and symbol enumeration checks a fixed mixed population. State comparisons cover
ACS2/ACS2ER populations, marks, numerosity, RNG, replay and training counters.

This is related to the predecessors' knowledge metric, but their reported
multi-goal values cannot be compared numerically without recomputation. Their
pyalcs matching used a truncated `zip` that ignored the goal portion of the
condition. This implementation matches the entire joined condition, including
both coordinate goal symbols, and measures the corrected goal-dependent model.

## Maze baseline execution and analysis

[`experiments/grid/`](../experiments/grid/) is the single shared execution path;
experiment-specific registrations and analysis stay in
[`maze-baselines/`](../experiments/maze-baselines/). Node guards verify clean pinned
source, musl binary hash, exact allocation identity, CPU model, preset and rows;
first-row and process watchdogs stop the phase on failure. Submission checks the
shared grant and test-only scheduling, counting pilot plus spent, reserved and
new hard limits against forty CPU-hours. Jobs use one CPU and 20–40 concurrency,
without host pinning, leases or laptop supervision. Raw data, accounting,
resolved plans, approvals and Polish reports stay outside Git.

The primary score is test success averaged equally over registered nominal
checkpoints within a seed, then across seeds 42–61. Paired ACS2ER-minus-ACS2
differences receive Student t(19) 95% intervals, critical value
2.093024054408263. Training and validation are diagnostic side blocks. The
threshold is the first registered nominal point where across-seed mean test
success reaches half its own ceiling, with no interpolation and null if absent.
If neither final lower 95% test bound exceeds its floor, retain the baseline for
successor methods; otherwise flag a maze as too easy for speed ranking if ACS2
already reaches 90% of its ceiling at the first point. Retain all configurations
and all three blocks regardless of this diagnostic verdict.

The pair-protocol local check used clean measurement commit
`38fcc300eee6210686a297ba3ad93b0a52e25d3d`, both agents and seeds 42–46 at
1k/10k/100k/200k interactions. At 200k all twelve test means exceeded their
own floors. The respective ACS2/ACS2ER test means were 0.2469/0.2235,
0.1775/0.1486, 0.1928/0.1739, 0.2306/0.1991, 0.2246/0.2281 and
0.2533/0.2000. Knowledge means ranged from 0.9885 to 1.0000. These sixty
short runs check measurement usefulness; they do not establish an agent
ranking. High anticipation coverage does not imply high goal-reaching success.

Before these results, `pair-pilot.json` fixed a 25% training/body cost-change
threshold for recalibration and the geometry-based 2M/4M horizons. Five-seed
local ACS2 cost per step increased 35.6% on Maze4 and 32.5% on Maze5 versus
the archived goal diagnostics. These laptop timing comparisons are coarse,
so a new seed-42 Lem pilot recalibrated the actual cluster costs rather than
reusing the old distribution's times. It used the grid checkpoints and the
same pinned measurement source; all twelve allocations completed and all
98 rows, identities and hashes passed checks. Its resolved plan SHA-256 is
`3ed1d2908d027ba1efa235d9dee3e99ff616be0c0274b0bb1dc440bfdd098d05`.
The retained musl binary SHA-256 is
`a9e5b6671100e56ec31e3b5502410f97f027e72acc8d7253c5e2cdab0601e0d7`.

The historical goal pilot spent 4,475 allocated CPU-seconds; the new pair
pilot spent 1,013, so both consume 5,488 seconds (1.5244 CPU-hours). Count
allocation `CPUTimeRAW` once, excluding duplicated batch/extern/step rows.
The new [`grid-plan.json`](../experiments/maze-baselines/grid-plan.json)
proposes 240 runs and 1,960 rows, in six arrays of forty single-CPU jobs,
concurrency forty, chained by `afterok`. Each array reserves its larger
agent limit: 7/8/10/10/5/3 minutes in the six-maze order. Limits use
`ceil((2.5 * seed42 body wall at budget + 90) / 60)`; the single-seed
forecast includes measured nonnegative allocation overhead.

The nominal grid forecast is 5.6294 CPU-hours; doubling it and adding both
pilots gives 12.7833 hours. The grid hard limits reserve 28.6667 hours,
or 30.1911 including both completed pilots, leaving 9.8089 hours below
forty. This is a forecast and allocation bound, not a performance conclusion.
The immutable plan bytes retain `grid_pending_approval`; the external approval
matching their SHA-256 authorized the completed twenty-seed pair grid.
`goal-grid-plan.json` records the superseded goal proposal. The composition
example retains its explicit `maze-goals-v1` diagnostic path and the archived
schema-2 full-pool path.

## Start-goal baseline results

The externally approved plan SHA-256 is
`913ce814484b742265ba88db09d72d4feaf8f981b200811454f9fce11b6b5a78`. All 240 runs and
1,960 schema-5 rows completed on Lem, with seeds 42–61 for both agents. Measurement
source `38fcc300eee6210686a297ba3ad93b0a52e25d3d` and musl binary
`a9e5b6671100e56ec31e3b5502410f97f027e72acc8d7253c5e2cdab0601e0d7` stayed pinned. Every
seed-42 learning field matches the new pair pilot (98 rows, 3,430 fields); all 960 raw
artifact hashes passed verification. No failures or retries occurred.

T/V/Test below denote the registered training, validation and test reset pairs; every
goal occurs in every block. Floors are exact random-policy references, rounded here;
ceilings are geometric reachability within the cap. The pair registration above
specifies the start law and beyond-cap pairs.

| Maze | Cap | Pairs T/V/Test | Floor T/V/Test | Ceiling T/V/Test | Budget |
| --- | --- | --- | --- | --- | --- |
| Maze4 | 5 | 378/162/162 | 0.09543/0.07237/0.07961 | 1.00000/0.98765/1.00000 | 2M |
| Maze5 | 8 | 888/222/222 | 0.08582/0.07695/0.07676 | 1.00000/1.00000/1.00000 | 2M |
| Maze6 | 10 | 888/222/222 | 0.10334/0.10225/0.10023 | 1.00000/1.00000/1.00000 | 2M |
| Maze7 | 10 | 828/216/216 | 0.10522/0.09140/0.09960 | 1.00000/1.00000/1.00000 | 2M |
| Woods14 | 18 | 228/57/57 | 0.12477/0.14139/0.13635 | 1.00000/1.00000/1.00000 | 4M |
| MazeMA | 9 | 120/45/45 | 0.13098/0.12651/0.11893 | 1.00000/1.00000/1.00000 | 2M |

Final test success is mean ± standard error across twenty seeds. The last column is mean
estimated training interactions per CPU-second, ACS2/ACS2ER, obtained separately within
each run from sampled CPU attribution.

| Maze | Final ACS2 test ± SE | Final ACS2ER test ± SE | Registered verdict | Training interactions/CPU-s A/ER |
| --- | --- | --- | --- | --- |
| Maze4 | 0.3253 ± 0.0094 | 0.2272 ± 0.0119 | compare | 81 315/21 670 |
| Maze5 | 0.2356 ± 0.0084 | 0.1604 ± 0.0096 | compare | 46 436/11 987 |
| Maze6 | 0.2849 ± 0.0105 | 0.1664 ± 0.0100 | compare | 44 998/10 985 |
| Maze7 | 0.2664 ± 0.0119 | 0.1799 ± 0.0103 | compare | 42 657/9 897 |
| Woods14 | 0.1974 ± 0.0143 | 0.1833 ± 0.0165 | compare | 311 886/71 098 |
| MazeMA | 0.2722 ± 0.0177 | 0.2144 ± 0.0181 | compare | 309 347/73 058 |

Allocation-only `sacct` CPUTimeRAW totals 19247 seconds (5.3464 CPU-hours) for the grid
and 24735 seconds (6.8708 hours) including both pilots; remaining reservations are zero.
The approved pre-submission bound was 30.1911 hours within forty. Process CPU (18521.01
seconds) and attributed training CPU (18357.43 seconds, estimated) are reported
separately, without adding them to allocation cost.

All final lower 95% test bounds exceed their own random floors; no configuration meets
the registered too-easy condition. No mean test curve reaches half its ceiling at a
registered point, so every threshold count is null. Individual primary paired intervals favor
ACS2 on Maze4–7 and contain zero on Woods14 and MazeMA. ACS2ER has higher
checkpoint-mean knowledge on every maze; final knowledge means are at least 0.9998 for
both agents. This separates anticipation coverage from goal-reaching policy success.

The registered primary comparison remains the equal-checkpoint mean within each seed on
Test, with paired ACS2ER-minus-ACS2 t(19) intervals. Final success is a separate
diagnostic for the registered verdict. Knowledge remains secondary. Full seed scores,
block curves, primary intervals, knowledge, costs and the Polish report remain outside
the checkout under the resolved `pair-grid/` result root; `maze-baselines/analyze.py`
reconstructs them with terminal accounting and approval checks. This finite 2M/4M
horizon makes no convergence claim.

## Hindsight copy updates and held-pair replay results

The approved registration is [`experiments/her-variants/plan.json`](../experiments/her-variants/plan.json), SHA-256
`e18aca0f513ac3f6b6c0b9a52063acc78d9dc1becf369bcd5e755f5050ac6444`.
The measurement clone stays at `a592a5bad8bbc13d62553cc09a72748182809879`;
the unchanged musl binary has SHA-256
`83ebf9a69d3d42cd8f275bab9f77f306fd25e5bcb7a665cf4771d169ab2ac3f2`.
Execution and analysis tools may evolve without rebuilding this measurement.

`acs2-agents` depends on `acs2-core` and `acs2-trajectory`; measurement constructs
its learners and implements their raw-episode environment port. Agents never
depend on measurement. `acs2er/episodic.rs` contains the original-only episodic
control, `acs2her/` contains the full, values and shortened values variants, and
`acs2er/one_update.rs` owns the diagnostic replay parameters beside ACS2ER's FIFO implementation.
Shared collection and update dispatch live in `episodic_replay.rs`; the full learning
step and replay sample live in `acs2-core::learning::replay`. Checkpoint identity and
codec, `Configuration`, `ReplaySample`, and multiplexer dynamics remain unchanged.

All episodic arms act epsilon-greedily with epsilon 0.8 on the episode's real
state joined with its real goal. They collect without learning, insert one
complete episode into a 10,000-step FIFO store, and then draw three times that
episode's length. Warmup requires at least one retained step after insertion;
skipped episodes are never repaid. Draws are uniform over retained transitions,
with replacement, so a one-step store supplies three updates. ALP/GA receive the
end-of-episode environment clock; replay never advances this physical clock.
Evaluation uses BestAction with its separate RNG and changes no learning state,
store, sampler stream, sidecar or counters.

The exact update rules are:

`acs2her::HindsightConfiguration` describes three independent choices with the fields
`copy_update`, `admissibility` and `relabeled_proportion`. `Preset::configuration()`
expands each named preset into those choices before constructing the shared episodic
learner. Full updates retain ALP, RL and optional GA; values-only updates retain only
the action-set RL application. Admissibility uses the existing trajectory enum.

The parameter type can express other combinations, which keeps the two choices usable
for trajectory utility. `acs2her::Agent::new` accepts only a named `Preset`, and the
measurement factory/CLI exposes only named presets with their declared proportion
interfaces, described below. Other update/admissibility combinations have no run name
and are not measured. Keeping that boundary
prevents an unregistered combination from being written under a measured arm's name.

| Arm | Relabeling | Update of an original or fallback | Update of a relabeled copy |
|---|---|---|---|
| `acs2er_episodic` | p=0, same episodic path | Core ACS2ER replay step: ALP, RL, optional GA | None |
| `acs2her` | Future, every transition, p=2/3 in this registration | Full step | Full step |
| `acs2her_values` | Future, every transition, selected p | Full step | Action-set RL only, changing r and ir |
| `acs2her_values_shortened` | Future, counterfactual episode admissibility, selected p | Full step | Action-set RL only |
| `her_values_p2of3` | Future, every transition, fixed p=2/3 | Full step | Action-set RL only |
| `acs2er_one_update` | Unchanged ACS2ER FIFO replay, one application per environment step | Full step | None |

Values copies bootstrap from the next state joined with the same copied goal.
They change no conditions, effects, marks, quality, numerosity, experience,
timestamps or population size. Copies equal to the original goal still belong
to the relabeled route. All research rewards and endings come from the task
objective: 1000/0 here, terminal goal reaches bootstrap zero, and time-limit
truncations bootstrap under the thesis preset. Sampler and learner truncation
modes must agree. The one-update observer forwards every random draw
unchanged and records selected original reward/done using a FIFO outcome
sidecar. It makes no additional random or objective calls, and its sidecar
logical bytes belong to replay memory. It has no new checkpoint interface.

Rows retain schema 5. The new arms add full and values-only application counts,
realized relabeled share, original/relabeled route composition, fallbacks,
objective cost by scoring/selection/provenance purpose, raw trajectory logical
bytes and replay memory. Counts are learning-step applications, including an
RL application whose action set may be empty. Full steps divided by actual
environment steps give observed model update volume. Every-transition values
copies have expected volume 3p per environment step, and full steps 3(1 - p);
shortening fallbacks increase the full-step volume. Actual
route counts, rather than requested p, determine the reported volume.

The private test-compiled HER oracle reproduces pyalcs copy rewards 0/1 and
`done=False` and invokes the full replay step. It has no research CLI mode.
Its 1000 single-step cases cover original and copied rewards/endings,
future/final/episode selection, expected/unexpected ALP, covering, marks,
reinforcement and bootstrap, comparing complete populations with P11's 1e-9
tolerance. No case increments numerosity or removes a classifier; all 3,406
post-step classifiers have num=1. Core subsumption is covered by the P3/P11 tests.
GA/PEE and overspecification are disabled; theta_i=0 excludes
the reference deletion-skip hazard. It cannot validate the reference's
exploration that ignored goals, exploitation learning, replay timing, retention
distribution or long-run growth. Defect contracts, actual RNG-stream checks,
independent match-formation counts, and the 60-row bit regression on all five
new arms and six mazes supplement it. The 98-row seed-42 baseline regression
preserves every learning, evaluation and knowledge field of the archived pair
grid. Those twenty-seed baselines are reused, never rerun for this study.

Tuning uses validation only, seeds 42--46 and the registered 2M/4M budgets and
points. For each values variant and maze separately, maximize checkpoint-mean
validation success within a seed, then the mean over five seeds. Scores within
1e-12 tie in favor of smaller p. The candidates are 1/3 and 2/3; 0.9 was removed
before tuning by the registered cost rule. In that registration the full variant is fixed at 2/3.
The main grid contains five arms, six mazes and seeds 42--61. If the selected
values p differs from 2/3, twenty additional fixed-p values runs provide the
update-rule ablation. Otherwise that ablation reuses twenty-seed, three-block
final-grid values rows. Validation-only tuning rows never enter test analysis.

Primary success is the test-block mean over all registered points within each
seed, then mean and SE over twenty seeds. Every registered difference pairs
those seed scores and uses a marginal 95% t(19) interval, critical value
2.093024054408263, without multiplicity correction. The tuned values-minus-full
comparison and the fixed-p values-minus-full update ablation have separate
interpretations. Knowledge curves and full applications per environment step
appear beside every values comparison in JSON and scientific SVG/PNG figures.

Both interaction thresholds use exact rational arithmetic: archived ACS2 final
mean test success and archived ACS2ER final mean test success. Success is an
integer count over each block's fixed pair count; means and >= comparisons use
Fraction. A crossing is the first registered nominal point, without
interpolation, or null. All 24 archived baseline crossings are independently
reproduced before analysis. This finite 2M/4M horizon makes no convergence claim.

Shared grid execution uses immutable operation snapshots outside the frozen
measurement clone, a shared STOP, node guards and one accounting scope over
all tuning, main-grid and control roots. Every submission checks the grant and
sbatch test-only result. Pilots, allocated CPUTimeRAW once per attempt, outstanding
hard reservations and every new limit must total at most sixty CPU-hours.
No lease, host pinning, laptop automation or new monitor is used. Fixed arms
reproduce seed-42 pilot rows; selected values reproduce five tuning seeds on
shared points, and p=2/3 additionally reproduces its pilot. Node identity
records are recalculated independently after pulling, before analysis. Raw
artifacts and the Polish report live outside Git under the approved study roots
in `~/tu_runs/5/` and `~/Desktop/tu-runs/5/`.

### Full hindsight copies with admissible goals

`acs2her_nontrivial` and `acs2her_shortened` are presets inside
`acs2-agents/src/acs2her/`, with parameters outside `Configuration`,
both with full copy updates and future goals, measured at p=2/3 in the admissibility study. The former applies
`FromNonGoalState`: the copied goal must not be reached at s_t. The latter applies
`CounterfactualEpisode`: it must not be reached at any of s_0 through s_t.
First arrivals remain admissible. An empty admissible distribution retains the
transition and falls back to its original goal with a full step. Capacity, warmup,
three draws per interaction, episode-end learning, real-goal acting, evaluation
and stream identities are unchanged. Proportion overrides remain refused for `acs2her_nontrivial`.

Only these row names emit `replay_diagnostics.wall_bumps`: `relabeled_draws`,
`unchanged_state`, `unchanged_state_terminal` and `proposals_equal_draws=true`.
The observer reads the scored states, stored achieved coordinates and already
derived termination; it makes no RNG or objective calls. Coordinate checks keep
moves between perceptual twins out of the wall count. Original and fallback
draws contribute none. This sampler has no proposal rejection distribution.
Historical reference wall counters remain unmeasured, rather than zero.

The [approved registration](../experiments/hindsight-admissibility/plan.json),
SHA-256 `f7dcf93ce08fa6eee9093736c5210e3c532cecfee5541e5f5475258aff91d2da`,
fixes six pair-protocol mazes, seeds 42--61, 240 runs and no tuning. All eight
registered points are retained, nine on Woods14; budgets are 2M interactions,
4M on Woods14. HER and episodic ER reuse the approved hindsight archive; ACS2
and ACS2ER reuse the pair-baseline archive through `grid/agent_names.json`.
The unchanged `fixtures/hindsight_admissibility_regression.json` pins the first
two points of all twelve pilot trajectories, including every portable old and
new field in binary64 bits. Earlier row names and pinned fixtures retain their
fields and bytes.

### Requested hindsight proportion and arm identity

`Preset::Acs2Her { proportion }` and `Preset::Acs2HerShortened { proportion }`
carry the requested relabeled proportion outside `Configuration`. The measurement
factory and `--relabel-proportion` forward any finite p in [0, 1]; omission keeps
exactly binary64 2/3. Copy updates remain full, future selection retains each
preset's own admissibility, and the store, warmup, schedule, acting, evaluation and
random streams are unchanged. All draws, including original-goal fallbacks, get
full steps. Existing 2/3 rows and every earlier pinned regression remain unchanged.
VCP explicitly constructs its old 2/3 configuration and exposes no new parameter.
The values presets retain their existing interfaces.

The `agent` field keeps the thesis name. The proportion study's manifest and
annotated row add a `row_arm` / `arm` label such as `acs2her_shortened_p1of2` or
`acs2her_p1of2`; the original binary rows are retained with independent hashes.
Shared collection requires the row proportion to equal its manifest setting and
keeps the fixed update/admissibility checks. Mechanical manifest derivation admits
only candidates registered for shortened tuning, only H@1/2 for the dose control,
and only the recomputed saved per-maze selection for a conditional test grid.
The nontrivial preset still refuses every override, including 2/3.

[`experiments/hindsight-proportion/`](../experiments/hindsight-proportion/README.md)
contains the cost pilot and pre-results registration. Tuning is validation-only on
seeds 42--46; every registered point and candidate is required, with the earlier
within-seed checkpoint mean and smaller-p tie rule at tolerance 1e-12. Before
selection, shortened tuning at 2/3 must reproduce the admissibility validation,
learning and knowledge fields in binary64 bits on all five seeds. Its twenty-seed
test runs are conditional on selection differing from 2/3. H@1/2 is an independent
dose control. S@2/3 minus H@1/2 plus H@1/2 minus H@2/3 decomposes the previous
contrast exactly in rational success arithmetic. Realized copy shares accompany
this approximate dose match. The registration fixes both test views, paired marginal
t(19) intervals, both exact baseline thresholds, diagnostics and a single allocation
scope. The thirty-run cost pilot had a five allocated CPU-hour cap including
reservations. The saved approval opens the registered tuning, dose control and
conditional test grids within 45 cumulative allocated CPU-hours, including the pilot.

The proportion cost pilot completed thirty seed-42 allocations and 245 rows for
4784 CPU-seconds (1.328889 CPU-hours), within its five-hour cap. All 49 shortened
2/3 validation, learning and knowledge rows reproduce the admissibility archive
in binary64 bits. The new proportion fixture pins 48 rows at the first two points
of the four new full-block settings on all six mazes. The pre-results proportion
plan retains all four candidates. The approved measurement source is `066e99f` and
the musl binary SHA-256 is
`f3e54a47fcd70229ebad65efc004b1ec9a58955901fc80fed16cf0deffb30d07`;
the grids reuse that binary without rebuilding it.

### Held-pair success after excluding reached goals

Each cell is test-success mean ± SE over twenty seeds, 42--61. The primary view
averages registered points equally within each seed; the final view uses only
the last point. Complete episodes retain the registered interaction overshoot.
These finite horizons do not establish convergence.

In the primary view, shortened HER exceeds episodic replay on all six mazes,
with positive marginal intervals. Its intervals against the original HER are
positive on Maze4--7 and Woods14; MazeMA includes zero. It also exceeds the
nontrivial rule on all six mazes. Removing only trivial copies does not improve
the original HER: its intervals are negative on Maze6, Maze7 and Woods14, and
include zero elsewhere. In the final view, shortened HER retains positive
intervals against episodic replay on Maze5--7 and Woods14, against original HER
on Maze6 and Woods14, and against the nontrivial rule on Maze5--7 and Woods14.
All remaining shortened-arm final contrasts include zero.

**Checkpoint means, twenty seeds:**

| Maze | Nontrivial | Shortened | HER | Episodic ER | ACS2 | ACS2ER |
|---|---|---|---|---|---|---|
| maze4 | 0.1760 ± 0.0035 | 0.2060 ± 0.0039 | 0.1847 ± 0.0041 | 0.1726 ± 0.0045 | 0.1934 ± 0.0038 | 0.1665 ± 0.0050 |
| maze5 | 0.1308 ± 0.0035 | 0.1595 ± 0.0029 | 0.1405 ± 0.0029 | 0.1110 ± 0.0035 | 0.1313 ± 0.0028 | 0.1161 ± 0.0033 |
| maze6 | 0.1398 ± 0.0032 | 0.1862 ± 0.0039 | 0.1565 ± 0.0024 | 0.1336 ± 0.0037 | 0.1570 ± 0.0035 | 0.1288 ± 0.0037 |
| maze7 | 0.1372 ± 0.0025 | 0.1725 ± 0.0030 | 0.1575 ± 0.0031 | 0.1380 ± 0.0035 | 0.1477 ± 0.0036 | 0.1371 ± 0.0033 |
| woods14 | 0.1516 ± 0.0036 | 0.2334 ± 0.0096 | 0.1649 ± 0.0053 | 0.1669 ± 0.0053 | 0.1848 ± 0.0063 | 0.1729 ± 0.0081 |
| mazema | 0.1871 ± 0.0053 | 0.2236 ± 0.0081 | 0.1990 ± 0.0083 | 0.1974 ± 0.0071 | 0.1874 ± 0.0065 | 0.1910 ± 0.0071 |

**Final registered points, twenty seeds:**

| Maze | Nontrivial | Shortened | HER | Episodic ER | ACS2 | ACS2ER |
|---|---|---|---|---|---|---|
| maze4 | 0.2167 ± 0.0075 | 0.2377 ± 0.0098 | 0.2250 ± 0.0096 | 0.2278 ± 0.0082 | 0.3253 ± 0.0094 | 0.2272 ± 0.0119 |
| maze5 | 0.1678 ± 0.0065 | 0.2056 ± 0.0052 | 0.1919 ± 0.0070 | 0.1457 ± 0.0066 | 0.2356 ± 0.0084 | 0.1604 ± 0.0096 |
| maze6 | 0.1793 ± 0.0069 | 0.2453 ± 0.0055 | 0.2092 ± 0.0049 | 0.1811 ± 0.0114 | 0.2849 ± 0.0105 | 0.1664 ± 0.0100 |
| maze7 | 0.1829 ± 0.0061 | 0.2269 ± 0.0063 | 0.2076 ± 0.0054 | 0.2012 ± 0.0119 | 0.2664 ± 0.0119 | 0.1799 ± 0.0103 |
| woods14 | 0.1588 ± 0.0073 | 0.2579 ± 0.0142 | 0.1833 ± 0.0082 | 0.2000 ± 0.0181 | 0.1974 ± 0.0143 | 0.1833 ± 0.0165 |
| mazema | 0.2167 ± 0.0092 | 0.2478 ± 0.0152 | 0.2133 ± 0.0135 | 0.2344 ± 0.0146 | 0.2722 ± 0.0177 | 0.2144 ± 0.0181 |

All five registered contrasts appear in both views below. Differences pair the
same twenty seed scores; intervals are marginal 95% Student t(19), critical
value 2.093024054408263, without multiplicity correction.

| Maze | View | Contrast | Paired mean ± SE | 95% interval |
|---|---|---|---|---|
| maze4 | checkpoint mean | Nontrivial − HER | -0.0087 ± 0.0044 | [-0.0178, 0.0005] |
| maze4 | checkpoint mean | Nontrivial − Episodic ER | 0.0034 ± 0.0051 | [-0.0073, 0.0142] |
| maze4 | checkpoint mean | Shortened − HER | 0.0213 ± 0.0053 | [0.0102, 0.0324] |
| maze4 | checkpoint mean | Shortened − Episodic ER | 0.0334 ± 0.0055 | [0.0219, 0.0449] |
| maze4 | checkpoint mean | Shortened − Nontrivial | 0.0299 ± 0.0053 | [0.0189, 0.0410] |
| maze4 | final point | Nontrivial − HER | -0.0083 ± 0.0122 | [-0.0339, 0.0173] |
| maze4 | final point | Nontrivial − Episodic ER | -0.0111 ± 0.0116 | [-0.0353, 0.0131] |
| maze4 | final point | Shortened − HER | 0.0127 ± 0.0146 | [-0.0178, 0.0431] |
| maze4 | final point | Shortened − Episodic ER | 0.0099 ± 0.0116 | [-0.0145, 0.0342] |
| maze4 | final point | Shortened − Nontrivial | 0.0210 ± 0.0117 | [-0.0034, 0.0454] |
| maze5 | checkpoint mean | Nontrivial − HER | -0.0098 ± 0.0047 | [-0.0196, 0.0001] |
| maze5 | checkpoint mean | Nontrivial − Episodic ER | 0.0198 ± 0.0041 | [0.0112, 0.0283] |
| maze5 | checkpoint mean | Shortened − HER | 0.0189 ± 0.0037 | [0.0111, 0.0268] |
| maze5 | checkpoint mean | Shortened − Episodic ER | 0.0485 ± 0.0052 | [0.0377, 0.0593] |
| maze5 | checkpoint mean | Shortened − Nontrivial | 0.0287 ± 0.0049 | [0.0184, 0.0391] |
| maze5 | final point | Nontrivial − HER | -0.0241 ± 0.0090 | [-0.0429, -0.0053] |
| maze5 | final point | Nontrivial − Episodic ER | 0.0221 ± 0.0110 | [-0.0009, 0.0451] |
| maze5 | final point | Shortened − HER | 0.0137 ± 0.0087 | [-0.0044, 0.0319] |
| maze5 | final point | Shortened − Episodic ER | 0.0599 ± 0.0099 | [0.0392, 0.0806] |
| maze5 | final point | Shortened − Nontrivial | 0.0378 ± 0.0094 | [0.0181, 0.0575] |
| maze6 | checkpoint mean | Nontrivial − HER | -0.0167 ± 0.0043 | [-0.0257, -0.0077] |
| maze6 | checkpoint mean | Nontrivial − Episodic ER | 0.0062 ± 0.0054 | [-0.0050, 0.0174] |
| maze6 | checkpoint mean | Shortened − HER | 0.0297 ± 0.0051 | [0.0190, 0.0404] |
| maze6 | checkpoint mean | Shortened − Episodic ER | 0.0526 ± 0.0055 | [0.0412, 0.0641] |
| maze6 | checkpoint mean | Shortened − Nontrivial | 0.0464 ± 0.0049 | [0.0362, 0.0567] |
| maze6 | final point | Nontrivial − HER | -0.0300 ± 0.0086 | [-0.0480, -0.0120] |
| maze6 | final point | Nontrivial − Episodic ER | -0.0018 ± 0.0141 | [-0.0313, 0.0277] |
| maze6 | final point | Shortened − HER | 0.0360 ± 0.0064 | [0.0226, 0.0495] |
| maze6 | final point | Shortened − Episodic ER | 0.0642 ± 0.0126 | [0.0379, 0.0905] |
| maze6 | final point | Shortened − Nontrivial | 0.0660 ± 0.0102 | [0.0446, 0.0874] |
| maze7 | checkpoint mean | Nontrivial − HER | -0.0204 ± 0.0040 | [-0.0288, -0.0119] |
| maze7 | checkpoint mean | Nontrivial − Episodic ER | -0.0009 ± 0.0047 | [-0.0106, 0.0089] |
| maze7 | checkpoint mean | Shortened − HER | 0.0150 ± 0.0046 | [0.0054, 0.0245] |
| maze7 | checkpoint mean | Shortened − Episodic ER | 0.0345 ± 0.0040 | [0.0261, 0.0428] |
| maze7 | checkpoint mean | Shortened − Nontrivial | 0.0353 ± 0.0041 | [0.0267, 0.0440] |
| maze7 | final point | Nontrivial − HER | -0.0248 ± 0.0070 | [-0.0393, -0.0102] |
| maze7 | final point | Nontrivial − Episodic ER | -0.0183 ± 0.0146 | [-0.0489, 0.0123] |
| maze7 | final point | Shortened − HER | 0.0192 ± 0.0092 | [-0.0001, 0.0385] |
| maze7 | final point | Shortened − Episodic ER | 0.0257 ± 0.0118 | [0.0010, 0.0504] |
| maze7 | final point | Shortened − Nontrivial | 0.0440 ± 0.0098 | [0.0235, 0.0644] |
| woods14 | checkpoint mean | Nontrivial − HER | -0.0134 ± 0.0058 | [-0.0254, -0.0013] |
| woods14 | checkpoint mean | Nontrivial − Episodic ER | -0.0153 ± 0.0052 | [-0.0261, -0.0045] |
| woods14 | checkpoint mean | Shortened − HER | 0.0685 ± 0.0117 | [0.0440, 0.0931] |
| woods14 | checkpoint mean | Shortened − Episodic ER | 0.0666 ± 0.0122 | [0.0410, 0.0921] |
| woods14 | checkpoint mean | Shortened − Nontrivial | 0.0819 ± 0.0110 | [0.0588, 0.1050] |
| woods14 | final point | Nontrivial − HER | -0.0246 ± 0.0092 | [-0.0438, -0.0053] |
| woods14 | final point | Nontrivial − Episodic ER | -0.0412 ± 0.0188 | [-0.0805, -0.0020] |
| woods14 | final point | Shortened − HER | 0.0746 ± 0.0174 | [0.0382, 0.1109] |
| woods14 | final point | Shortened − Episodic ER | 0.0579 ± 0.0215 | [0.0130, 0.1028] |
| woods14 | final point | Shortened − Nontrivial | 0.0991 ± 0.0176 | [0.0622, 0.1361] |
| mazema | checkpoint mean | Nontrivial − HER | -0.0119 ± 0.0107 | [-0.0344, 0.0105] |
| mazema | checkpoint mean | Nontrivial − Episodic ER | -0.0103 ± 0.0092 | [-0.0295, 0.0089] |
| mazema | checkpoint mean | Shortened − HER | 0.0246 ± 0.0132 | [-0.0031, 0.0522] |
| mazema | checkpoint mean | Shortened − Episodic ER | 0.0262 ± 0.0113 | [0.0026, 0.0499] |
| mazema | checkpoint mean | Shortened − Nontrivial | 0.0365 ± 0.0094 | [0.0168, 0.0563] |
| mazema | final point | Nontrivial − HER | 0.0033 ± 0.0170 | [-0.0323, 0.0389] |
| mazema | final point | Nontrivial − Episodic ER | -0.0178 ± 0.0158 | [-0.0508, 0.0152] |
| mazema | final point | Shortened − HER | 0.0344 ± 0.0253 | [-0.0184, 0.0873] |
| mazema | final point | Shortened − Episodic ER | 0.0133 ± 0.0153 | [-0.0187, 0.0454] |
| mazema | final point | Shortened − Nontrivial | 0.0311 ± 0.0184 | [-0.0074, 0.0696] |

### Exact crossings of archived success thresholds

Integer exhaustive success counts and `Fraction` arithmetic recover each curve
and both archived final-mean thresholds. A crossing is the first registered
nominal point meeting >=, without interpolation; null means no crossing in the
registered horizon. All 24 archived baseline crossings are reproduced.

**Archived ACS2 final-mean threshold:**

| Maze | Exact threshold | Nontrivial | Shortened | HER | Episodic ER | ACS2 | ACS2ER |
|---|---|---|---|---|---|---|---|
| maze4 | 527/1620 | null | null | null | null | 2000000 | null |
| maze5 | 523/2220 | null | null | null | null | 1000000 | null |
| maze6 | 253/888 | null | null | null | null | 1000000 | null |
| maze7 | 1151/4320 | null | null | null | null | 2000000 | null |
| woods14 | 15/76 | null | 3000 | null | 4000000 | 100000 | 30000 |
| mazema | 49/180 | null | 100000 | null | null | 2000000 | null |

**Archived ACS2ER final-mean threshold:**

| Maze | Exact threshold | Nontrivial | Shortened | HER | Episodic ER | ACS2 | ACS2ER |
|---|---|---|---|---|---|---|---|
| maze4 | 92/405 | 30000 | 30000 | 30000 | 300000 | 300000 | 2000000 |
| maze5 | 89/555 | 100000 | 30000 | 30000 | null | 300000 | 1000000 |
| maze6 | 739/4440 | 30000 | 30000 | 30000 | 300000 | 300000 | 100000 |
| maze7 | 259/1440 | 100000 | 30000 | 30000 | 300000 | 300000 | 100000 |
| woods14 | 11/60 | null | 3000 | 300000 | 100000 | 100000 | 30000 |
| mazema | 193/900 | 30000 | 10000 | 10000 | 30000 | 100000 | 30000 |

### Copy composition and first-action values

The following final-point shares are mean ± SE across twenty seeds. Trivial,
post-goal, rewarded and wall shares condition on relabeled draws; fallbacks
condition on all draws. The final column conditions on relabeled wall draws.
The JSON exports both views, complete curves and the same diagnostics beside
each contrast. Every new row has three full steps and ten training match
formations per actual interaction. No values-only updates occur.

| Maze | Arm | Trivial % | After goal % | Fallback % | Rewarded % | Wall % | Terminal given wall % |
|---|---|---|---|---|---|---|---|
| maze4 | Nontrivial | 0.000 ± 0.000 | 17.141 ± 0.046 | 8.068 ± 0.019 | 49.129 ± 0.014 | 26.858 ± 0.023 | 0.000 ± 0.000 |
| maze4 | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.749 ± 0.036 | 44.352 ± 0.009 | 26.595 ± 0.028 | 0.000 ± 0.000 |
| maze5 | Nontrivial | 0.000 ± 0.000 | 24.918 ± 0.047 | 5.907 ± 0.015 | 38.906 ± 0.011 | 34.608 ± 0.025 | 0.000 ± 0.000 |
| maze5 | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.619 ± 0.042 | 32.400 ± 0.008 | 33.878 ± 0.018 | 0.000 ± 0.000 |
| maze6 | Nontrivial | 0.000 ± 0.000 | 28.018 ± 0.060 | 4.624 ± 0.018 | 35.371 ± 0.012 | 33.937 ± 0.043 | 0.000 ± 0.000 |
| maze6 | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 13.093 ± 0.040 | 28.307 ± 0.008 | 32.388 ± 0.029 | 0.000 ± 0.000 |
| maze7 | Nontrivial | 0.000 ± 0.000 | 28.933 ± 0.097 | 4.737 ± 0.021 | 35.429 ± 0.017 | 35.201 ± 0.056 | 0.000 ± 0.000 |
| maze7 | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 13.560 ± 0.044 | 28.316 ± 0.009 | 33.651 ± 0.028 | 0.000 ± 0.000 |
| woods14 | Nontrivial | 0.000 ± 0.000 | 48.945 ± 0.211 | 5.537 ± 0.018 | 29.139 ± 0.048 | 57.529 ± 0.017 | 0.000 ± 0.000 |
| woods14 | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 22.408 ± 0.246 | 18.113 ± 0.040 | 57.156 ± 0.013 | 0.000 ± 0.000 |
| mazema | Nontrivial | 0.000 ± 0.000 | 32.487 ± 0.144 | 9.551 ± 0.020 | 36.843 ± 0.032 | 48.770 ± 0.021 | 0.000 ± 0.000 |
| mazema | Shortened | 0.000 ± 0.000 | 0.000 ± 0.000 | 21.811 ± 0.093 | 29.508 ± 0.016 | 48.459 ± 0.021 | 0.000 ± 0.000 |

Value gaps are first-action estimate minus actual discounted return on the
test block, at the final point, mean ± SE over twenty seeds. Failed-pair means
are decomposed algebraically from all/successful means and exhaustive integer
pair counts, with binary64 rounding; empty conditional groups remain null.

| Maze | Arm | All test pairs | Successful pairs | Failed pairs |
|---|---|---|---|---|
| maze4 | Nontrivial | 774.46 ± 6.79 | 42.48 ± 2.19 | 976.73 ± 0.30 |
| maze4 | Shortened | 744.32 ± 8.71 | 37.33 ± 2.17 | 964.29 ± 0.36 |
| maze4 | HER | 762.98 ± 8.66 | 41.68 ± 2.20 | 972.09 ± 0.42 |
| maze4 | Episodic ER | 587.04 ± 7.10 | -111.07 ± 5.63 | 792.63 ± 4.78 |
| maze5 | Nontrivial | 813.98 ± 5.53 | 46.93 ± 3.29 | 968.32 ± 0.32 |
| maze5 | Shortened | 766.52 ± 4.27 | 55.70 ± 2.70 | 950.37 ± 0.55 |
| maze5 | HER | 789.19 ± 5.99 | 52.61 ± 3.12 | 963.75 ± 0.29 |
| maze5 | Episodic ER | 576.94 ± 6.82 | -183.46 ± 5.72 | 706.31 ± 4.48 |
| maze6 | Nontrivial | 800.50 ± 6.00 | 41.25 ± 3.16 | 965.95 ± 0.38 |
| maze6 | Shortened | 725.30 ± 4.81 | 49.33 ± 2.38 | 944.80 ± 0.54 |
| maze6 | HER | 769.53 ± 3.94 | 49.00 ± 2.60 | 959.98 ± 0.29 |
| maze6 | Episodic ER | 546.68 ± 8.97 | -176.30 ± 6.90 | 705.81 ± 4.51 |
| maze7 | Nontrivial | 798.74 ± 5.06 | 43.94 ± 3.46 | 967.24 ± 0.22 |
| maze7 | Shortened | 741.83 ± 5.43 | 41.46 ± 2.51 | 947.12 ± 0.51 |
| maze7 | HER | 772.17 ± 4.67 | 44.80 ± 2.30 | 962.62 ± 0.39 |
| maze7 | Episodic ER | 555.56 ± 8.52 | -147.85 ± 8.24 | 731.57 ± 4.29 |
| woods14 | Nontrivial | 812.00 ± 6.75 | 1.00 ± 2.70 | 964.77 ± 0.68 |
| woods14 | Shortened | 682.88 ± 8.57 | 32.52 ± 12.09 | 905.08 ± 1.77 |
| woods14 | HER | 777.91 ± 7.25 | 4.31 ± 3.60 | 951.11 ± 0.91 |
| woods14 | Episodic ER | 432.81 ± 14.59 | -308.44 ± 15.46 | 615.42 ± 8.97 |
| mazema | Nontrivial | 765.78 ± 8.53 | 18.73 ± 2.16 | 972.19 ± 0.45 |
| mazema | Shortened | 707.68 ± 13.02 | 6.33 ± 4.01 | 937.84 ± 1.29 |
| mazema | HER | 761.59 ± 12.52 | 17.09 ± 2.67 | 963.33 ± 0.65 |
| mazema | Episodic ER | 541.44 ± 12.22 | -171.28 ± 9.11 | 759.33 ± 6.62 |

Both new rules eliminate trivial copies and rewarded wall copies; shortening
also eliminates all post-goal copies. Under the nontrivial rule, final post-goal
shares remain 17.1--48.9%. Shortening reduces the final mean value gap relative
to original HER on every maze, but its 683--767 gap remains above episodic
replay's 433--587. The nontrivial rule has larger mean gaps than original HER
on every maze. These are registered descriptive diagnostics, without additional
hypothesis tests.

Changing admissibility also changes goal weights and the original-goal fallback
share. The contrasts estimate the complete registered rule, without isolating
a causal effect of trivial copies on value bias. Unrewarded wall copies remain
admissible. No differently tuned values-only contrast is included.

### Population, objective work and verified allocations

Population, knowledge and logical memory are final-point mean ± SE across
twenty seeds. Logical memory is a lower bound. Objective calls per draw separate
scoring, admissibility selection and provenance; raw totals and both views remain
in the exports. Allocation CPUTimeRAW, process CPU and training wall time are
distinct measurements. Historical reference allocations are not charged again.

| Maze | Arm | Knowledge | Population | Logical MiB | Allocated CPU-s / seed | Process CPU-s / seed | Scoring | Selection | Provenance |
|---|---|---|---|---|---|---|---|---|---|
| maze4 | Nontrivial | 1.0000 ± 0.0000 | 929.0 ± 19.4 | 0.746 ± 0.007 | 109.0 ± 2.4 | 104.7 ± 2.7 | 2.000 ± 0.000 | 1.389 ± 0.001 | 2.679 ± 0.001 |
| maze4 | Shortened | 1.0000 ± 0.0000 | 947.6 ± 18.1 | 0.752 ± 0.006 | 109.1 ± 2.7 | 106.7 ± 2.7 | 2.000 ± 0.000 | 2.791 ± 0.003 | 1.592 ± 0.001 |
| maze5 | Nontrivial | 1.0000 ± 0.0000 | 1365.8 ± 28.2 | 0.856 ± 0.010 | 185.5 ± 4.8 | 180.1 ± 4.4 | 2.000 ± 0.000 | 1.725 ± 0.001 | 4.756 ± 0.002 |
| maze5 | Shortened | 1.0000 ± 0.0000 | 1447.5 ± 24.4 | 0.885 ± 0.009 | 190.6 ± 3.8 | 186.6 ± 3.7 | 2.000 ± 0.000 | 4.736 ± 0.005 | 2.428 ± 0.003 |
| maze6 | Nontrivial | 1.0000 ± 0.0000 | 1613.2 ± 25.8 | 0.930 ± 0.009 | 219.7 ± 4.3 | 215.1 ± 4.3 | 2.000 ± 0.000 | 1.989 ± 0.002 | 6.513 ± 0.006 |
| maze6 | Shortened | 1.0000 ± 0.0000 | 1680.0 ± 21.6 | 0.953 ± 0.008 | 228.6 ± 3.8 | 224.0 ± 3.7 | 2.000 ± 0.000 | 6.641 ± 0.007 | 2.861 ± 0.003 |
| maze7 | Nontrivial | 1.0000 ± 0.0000 | 1727.5 ± 28.8 | 0.970 ± 0.010 | 236.1 ± 4.6 | 231.3 ± 4.5 | 2.000 ± 0.000 | 1.956 ± 0.003 | 6.384 ± 0.009 |
| maze7 | Shortened | 1.0000 ± 0.0000 | 1717.5 ± 18.0 | 0.967 ± 0.006 | 229.1 ± 2.8 | 225.0 ± 2.8 | 2.000 ± 0.000 | 6.495 ± 0.009 | 2.892 ± 0.003 |
| woods14 | Nontrivial | 1.0000 ± 0.0000 | 282.1 ± 10.2 | 0.437 ± 0.004 | 70.7 ± 1.9 | 68.5 ± 1.9 | 2.000 ± 0.000 | 1.738 ± 0.003 | 8.960 ± 0.022 |
| woods14 | Shortened | 1.0000 ± 0.0000 | 281.1 ± 8.8 | 0.438 ± 0.003 | 71.0 ± 1.6 | 68.7 ± 1.6 | 2.000 ± 0.000 | 8.109 ± 0.070 | 6.003 ± 0.029 |
| mazema | Nontrivial | 1.0000 ± 0.0000 | 247.8 ± 4.9 | 0.459 ± 0.002 | 35.8 ± 0.6 | 33.9 ± 0.6 | 2.000 ± 0.000 | 1.460 ± 0.001 | 4.528 ± 0.004 |
| mazema | Shortened | 1.0000 ± 0.0000 | 250.2 ± 6.8 | 0.460 ± 0.002 | 35.6 ± 0.8 | 34.1 ± 0.8 | 2.000 ± 0.000 | 3.864 ± 0.009 | 3.096 ± 0.006 |

All **240 runs and 1960 rows** completed in 240 attempts.
The grid used **34414 allocated CPU-seconds**; including the
1723-second pilot, the cumulative cost is **36137 seconds =
10.038056 CPU-hours**, within thirty approved hours.
All 98 seed-42 pilot-overlapping rows reproduce every point and all
three blocks in binary64 bits, excluding only source/hardware identity and wall
times. Both raw copies are independently checksum-verified. An independent
reconstruction from exported integer pair counts verifies all sixty contrasts,
both sets of seed summaries, seventy-two crossings and the allocation total.

Measurement remains clean source `3828e430b13138b7458d65a840c1c833382f6c4a`,
musl SHA-256 `a7422da3904e9b0d1a5df2152c3508bda66f27f86651ee3af929e230e9391893`,
without rebuilding. The source/Cargo diff is empty. Full gates pass 317 Rust
tests and 257 Python tests, including 38 admissibility tests. P9 columns 1--7
are unchanged; cleaning all workspace packages before Clippy retains the 22
older warnings with none in the additions. Both required negative-test mutations
fail before submission. Reproduction commands and archive tools are in
[`experiments/hindsight-admissibility/`](../experiments/hindsight-admissibility/).

### Validation selections and control admission

The two candidates were evaluated on five validation seeds at full registered budgets.
All shortened cells selected 1/3. Every-transition values selected 1/3 except Woods14,
which selected 2/3. The following scores are means over points within each seed,
then over five seeds. No test rows participated in selection.

| Maze | Values scores: 1/3, 2/3 | Selected p | Shortened scores: 1/3, 2/3 | Selected p |
|---|---|---|---|---|
| maze4 | 0.148148, 0.119136 | 1/3 | 0.141821, 0.130864 | 1/3 |
| maze5 | 0.111824, 0.094820 | 1/3 | 0.126239, 0.110360 | 1/3 |
| maze6 | 0.115878, 0.088401 | 1/3 | 0.143694, 0.120946 | 1/3 |
| maze7 | 0.109375, 0.091551 | 1/3 | 0.123495, 0.113542 | 1/3 |
| woods14 | 0.128655, 0.138012 | 2/3 | 0.201170, 0.191033 | 1/3 |
| mazema | 0.199444, 0.166667 | 1/3 | 0.237222, 0.197222 | 1/3 |

Five fixed-p control cells were admitted immediately after selection, under the shared
budget. Woods14 reused its twenty final-grid values seeds and all three blocks; it
allocated no extra runs. Admission decisions are durable in `control-admission.jsonl`.

| Control cell | New hard limit, CPU-s | Spent before admission | Reserved before admission | Bound including pilots and new limit, CPU-h |
|---|---:|---:|---:|---:|
| maze4 | 4800 | 18359 | 0 | 7.9456 |
| maze5 | 7200 | 18359 | 4800 | 9.9456 |
| maze6 | 8400 | 18359 | 12000 | 12.2789 |
| maze7 | 8400 | 18359 | 20400 | 14.6122 |
| mazema | 2400 | 18359 | 28800 | 15.2789 |

### Test success and paired differences

Each cell below is primary mean ± SE over twenty seeds, 42--61. The mean uses all
eight registered points, or nine on Woods14; it is not final-point success. Budgets
remain 2M interactions, 4M on Woods14. Caps are 5, 8, 10, 10, 18 and 9 respectively.
Training, validation and test pair blocks retain the archived protocol and hashes.

| Maze | ACS2 | ACS2ER | ACS2ER episodic | ACS2HER | ACS2HER values | ACS2HER values shortened | ACS2ER one update | Values p=2/3 |
|---|---|---|---|---|---|---|---|---|
| maze4 | 0.1934 ± 0.0038 | 0.1665 ± 0.0050 | 0.1726 ± 0.0045 | 0.1847 ± 0.0041 | 0.1576 ± 0.0036 | 0.1672 ± 0.0049 | 0.1694 ± 0.0045 | 0.1390 ± 0.0043 |
| maze5 | 0.1313 ± 0.0028 | 0.1161 ± 0.0033 | 0.1110 ± 0.0035 | 0.1405 ± 0.0029 | 0.1111 ± 0.0020 | 0.1325 ± 0.0026 | 0.1145 ± 0.0031 | 0.0981 ± 0.0021 |
| maze6 | 0.1570 ± 0.0035 | 0.1288 ± 0.0037 | 0.1336 ± 0.0037 | 0.1565 ± 0.0024 | 0.1213 ± 0.0024 | 0.1365 ± 0.0027 | 0.1346 ± 0.0028 | 0.1018 ± 0.0029 |
| maze7 | 0.1477 ± 0.0036 | 0.1371 ± 0.0033 | 0.1380 ± 0.0035 | 0.1575 ± 0.0031 | 0.1244 ± 0.0030 | 0.1450 ± 0.0023 | 0.1294 ± 0.0036 | 0.0974 ± 0.0024 |
| woods14 | 0.1848 ± 0.0063 | 0.1729 ± 0.0081 | 0.1669 ± 0.0053 | 0.1649 ± 0.0053 | 0.1360 ± 0.0036 | 0.1871 ± 0.0054 | 0.1735 ± 0.0055 | 0.1360 ± 0.0036 |
| mazema | 0.1874 ± 0.0065 | 0.1910 ± 0.0071 | 0.1974 ± 0.0071 | 0.1990 ± 0.0083 | 0.1757 ± 0.0076 | 0.1958 ± 0.0090 | 0.1835 ± 0.0061 | 0.1611 ± 0.0029 |

All ten registered paired contrasts follow, including the separate fixed-p ablation.
Intervals are marginal and carry no multiplicity correction. Each values contrast in
`analysis/results.json` also contains both arms' full-update and knowledge summaries
and their complete point curves. The six `*-values-comparisons.svg` figures put its
primary interval, knowledge curve and observed update-volume curve in the same row.

**maze4**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | +0.0121 | 0.0059 | [-0.0002, +0.0245] |
| ACS2HER values − ACS2ER episodic | -0.0150 | 0.0049 | [-0.0253, -0.0047] |
| ACS2HER values shortened − ACS2ER episodic | -0.0054 | 0.0064 | [-0.0189, +0.0081] |
| ACS2HER values − ACS2HER | -0.0271 | 0.0059 | [-0.0393, -0.0148] |
| ACS2HER values shortened − ACS2HER values | +0.0095 | 0.0042 | [+0.0008, +0.0183] |
| ACS2ER episodic − ACS2ER | +0.0061 | 0.0059 | [-0.0063, +0.0185] |
| ACS2ER episodic − ACS2 | -0.0208 | 0.0049 | [-0.0311, -0.0105] |
| ACS2ER one update − ACS2ER | +0.0029 | 0.0068 | [-0.0114, +0.0172] |
| ACS2ER one update − ACS2 | -0.0240 | 0.0068 | [-0.0382, -0.0098] |
| Values p=2/3 − ACS2HER | -0.0458 | 0.0067 | [-0.0598, -0.0317] |

**maze5**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | +0.0295 | 0.0047 | [+0.0197, +0.0394] |
| ACS2HER values − ACS2ER episodic | +0.0001 | 0.0049 | [-0.0101, +0.0103] |
| ACS2HER values shortened − ACS2ER episodic | +0.0215 | 0.0041 | [+0.0130, +0.0300] |
| ACS2HER values − ACS2HER | -0.0294 | 0.0036 | [-0.0369, -0.0220] |
| ACS2HER values shortened − ACS2HER values | +0.0214 | 0.0036 | [+0.0138, +0.0290] |
| ACS2ER episodic − ACS2ER | -0.0051 | 0.0052 | [-0.0160, +0.0058] |
| ACS2ER episodic − ACS2 | -0.0203 | 0.0049 | [-0.0306, -0.0100] |
| ACS2ER one update − ACS2ER | -0.0016 | 0.0051 | [-0.0122, +0.0090] |
| ACS2ER one update − ACS2 | -0.0168 | 0.0039 | [-0.0250, -0.0085] |
| Values p=2/3 − ACS2HER | -0.0425 | 0.0036 | [-0.0501, -0.0349] |

**maze6**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | +0.0229 | 0.0048 | [+0.0127, +0.0330] |
| ACS2HER values − ACS2ER episodic | -0.0124 | 0.0042 | [-0.0211, -0.0036] |
| ACS2HER values shortened − ACS2ER episodic | +0.0029 | 0.0044 | [-0.0062, +0.0121] |
| ACS2HER values − ACS2HER | -0.0352 | 0.0033 | [-0.0423, -0.0282] |
| ACS2HER values shortened − ACS2HER values | +0.0153 | 0.0040 | [+0.0070, +0.0236] |
| ACS2ER episodic − ACS2ER | +0.0048 | 0.0060 | [-0.0077, +0.0174] |
| ACS2ER episodic − ACS2 | -0.0233 | 0.0047 | [-0.0331, -0.0136] |
| ACS2ER one update − ACS2ER | +0.0058 | 0.0047 | [-0.0040, +0.0155] |
| ACS2ER one update − ACS2 | -0.0224 | 0.0044 | [-0.0316, -0.0132] |
| Values p=2/3 − ACS2HER | -0.0547 | 0.0042 | [-0.0635, -0.0459] |

**maze7**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | +0.0195 | 0.0051 | [+0.0088, +0.0302] |
| ACS2HER values − ACS2ER episodic | -0.0137 | 0.0049 | [-0.0240, -0.0034] |
| ACS2HER values shortened − ACS2ER episodic | +0.0070 | 0.0048 | [-0.0030, +0.0169] |
| ACS2HER values − ACS2HER | -0.0332 | 0.0037 | [-0.0409, -0.0254] |
| ACS2HER values shortened − ACS2HER values | +0.0206 | 0.0039 | [+0.0126, +0.0287] |
| ACS2ER episodic − ACS2ER | +0.0009 | 0.0035 | [-0.0064, +0.0082] |
| ACS2ER episodic − ACS2 | -0.0096 | 0.0043 | [-0.0186, -0.0007] |
| ACS2ER one update − ACS2ER | -0.0077 | 0.0040 | [-0.0161, +0.0007] |
| ACS2ER one update − ACS2 | -0.0183 | 0.0043 | [-0.0273, -0.0092] |
| Values p=2/3 − ACS2HER | -0.0601 | 0.0030 | [-0.0663, -0.0539] |

**woods14**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | -0.0019 | 0.0064 | [-0.0154, +0.0115] |
| ACS2HER values − ACS2ER episodic | -0.0309 | 0.0065 | [-0.0444, -0.0174] |
| ACS2HER values shortened − ACS2ER episodic | +0.0203 | 0.0070 | [+0.0056, +0.0350] |
| ACS2HER values − ACS2HER | -0.0289 | 0.0067 | [-0.0430, -0.0149] |
| ACS2HER values shortened − ACS2HER values | +0.0512 | 0.0064 | [+0.0378, +0.0646] |
| ACS2ER episodic − ACS2ER | -0.0060 | 0.0089 | [-0.0247, +0.0126] |
| ACS2ER episodic − ACS2 | -0.0179 | 0.0080 | [-0.0346, -0.0013] |
| ACS2ER one update − ACS2ER | +0.0006 | 0.0093 | [-0.0189, +0.0201] |
| ACS2ER one update − ACS2 | -0.0113 | 0.0091 | [-0.0304, +0.0078] |
| Values p=2/3 − ACS2HER | -0.0289 | 0.0067 | [-0.0430, -0.0149] |

**mazema**, twenty paired seeds:

| Left − right | Difference | SE | Marginal 95% t(19) interval |
|---|---:|---:|---|
| ACS2HER − ACS2ER episodic | +0.0017 | 0.0117 | [-0.0228, +0.0261] |
| ACS2HER values − ACS2ER episodic | -0.0217 | 0.0106 | [-0.0438, +0.0005] |
| ACS2HER values shortened − ACS2ER episodic | -0.0015 | 0.0120 | [-0.0267, +0.0236] |
| ACS2HER values − ACS2HER | -0.0233 | 0.0120 | [-0.0485, +0.0019] |
| ACS2HER values shortened − ACS2HER values | +0.0201 | 0.0132 | [-0.0075, +0.0478] |
| ACS2ER episodic − ACS2ER | +0.0064 | 0.0111 | [-0.0169, +0.0297] |
| ACS2ER episodic − ACS2 | +0.0100 | 0.0096 | [-0.0100, +0.0300] |
| ACS2ER one update − ACS2ER | -0.0075 | 0.0069 | [-0.0219, +0.0069] |
| ACS2ER one update − ACS2 | -0.0039 | 0.0092 | [-0.0231, +0.0153] |
| Values p=2/3 − ACS2HER | -0.0379 | 0.0088 | [-0.0564, -0.0195] |

ACS2HER improves primary success over ACS2ER episodic on Maze5--7 with intervals above
zero; Maze4, Woods14 and MazeMA remain uncertain. Fixed-p values is below full on all
six mazes. The comparison changes model update volume from three to approximately
one full application per interaction, with slower early knowledge acquisition; it
does not identify the value estimator's quality separately from model learning dose.
Shortening improves the tuned values result on Maze4--7 and Woods14; MazeMA is
uncertain. The Woods14 shortening contrast also changes selected p from 2/3 to 1/3.
ACS2HER values shortened improves over ACS2ER episodic on Maze5 and Woods14. Neither episodic
ER nor ACS2ER one update has a positive interval excluding zero against archived ACS2ER on any maze.

### Exact interaction thresholds

Registered thresholds are fractions reconstructed from archived final test counts.
Both archived baselines and all six measured arms are evaluated against both thresholds.

| Maze | ACS2 final mean threshold | ACS2ER final mean threshold |
|---|---|---|
| maze4 | 527/1620 | 92/405 |
| maze5 | 523/2220 | 89/555 |
| maze6 | 253/888 | 739/4440 |
| maze7 | 1151/4320 | 259/1440 |
| woods14 | 15/76 | 11/60 |
| mazema | 49/180 | 193/900 |

Each cell below gives the first nominal point for **ACS2 threshold / ACS2ER threshold**,
as exact integer interactions. `null` is no crossing at a registered point; it is not
a claim that a threshold is unreachable. The 24 archived-baseline crossings match the
registration exactly. No interpolation or rounded-float comparison is used.

| Maze | ACS2 | ACS2ER | ACS2ER episodic | ACS2HER | ACS2HER values | ACS2HER values shortened | ACS2ER one update | Values p=2/3 |
|---|---|---|---|---|---|---|---|---|
| maze4 | 2000000 / 300000 | null / 2000000 | null / 300000 | null / 30000 | null / null | null / null | null / 300000 | null / null |
| maze5 | 1000000 / 300000 | null / 1000000 | null / null | null / 30000 | null / null | null / 300000 | null / 1000000 | null / null |
| maze6 | 1000000 / 300000 | null / 100000 | null / 300000 | null / 30000 | null / null | null / 300000 | null / 300000 | null / null |
| maze7 | 2000000 / 300000 | null / 100000 | null / 300000 | null / 30000 | null / 1000000 | null / 100000 | null / 1000000 | null / null |
| woods14 | 100000 / 100000 | 30000 / 30000 | 4000000 / 100000 | null / 300000 | null / null | 10000 / 10000 | 30000 / 30000 | null / null |
| mazema | 2000000 / 100000 | null / 30000 | null / 30000 | null / 10000 | null / 300000 | null / 30000 | null / 100000 | null / null |

### Realized copies, model updates and knowledge

The following means ± SE use the same checkpoint averaging and twenty seeds. Full
applications divide cumulative full-step counts by actual physical interactions,
including episode overshoot. Values applications fill the remaining replay budget.
Original and fallback routes receive the full step. Total replay volume is three for
episodic arms, one for ACS2ER one update; archived online ACS2 has one full application per step.

| Maze | Arm | Realized copy share | Full applications / interaction | Knowledge |
|---|---|---|---|---|
| maze4 | ACS2 | — | 1.0000 ± 0.0000 | 0.7619 ± 0.0013 |
| maze4 | ACS2ER | — | 2.9994 ± 0.0000 | 0.8878 ± 0.0022 |
| maze4 | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.8892 ± 0.0013 |
| maze4 | ACS2HER | 0.6672 ± 0.0003 | 3.0000 ± 0.0000 | 0.8818 ± 0.0013 |
| maze4 | ACS2HER values | 0.3333 ± 0.0003 | 2.0001 ± 0.0010 | 0.8465 ± 0.0018 |
| maze4 | ACS2HER values shortened | 0.2587 ± 0.0007 | 2.2240 ± 0.0021 | 0.8537 ± 0.0023 |
| maze4 | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.7674 ± 0.0017 |
| maze4 | Values p=2/3 | 0.6673 ± 0.0004 | 0.9980 ± 0.0011 | 0.7674 ± 0.0017 |
| maze5 | ACS2 | — | 1.0000 ± 0.0000 | 0.7225 ± 0.0013 |
| maze5 | ACS2ER | — | 2.9994 ± 0.0000 | 0.8486 ± 0.0019 |
| maze5 | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.8458 ± 0.0013 |
| maze5 | ACS2HER | 0.6665 ± 0.0004 | 3.0000 ± 0.0000 | 0.8441 ± 0.0012 |
| maze5 | ACS2HER values | 0.3343 ± 0.0003 | 1.9970 ± 0.0010 | 0.7997 ± 0.0018 |
| maze5 | ACS2HER values shortened | 0.2602 ± 0.0009 | 2.2195 ± 0.0026 | 0.8115 ± 0.0022 |
| maze5 | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.7303 ± 0.0018 |
| maze5 | Values p=2/3 | 0.6673 ± 0.0004 | 0.9980 ± 0.0012 | 0.7208 ± 0.0020 |
| maze6 | ACS2 | — | 1.0000 ± 0.0000 | 0.7194 ± 0.0019 |
| maze6 | ACS2ER | — | 2.9994 ± 0.0000 | 0.8453 ± 0.0017 |
| maze6 | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.8439 ± 0.0019 |
| maze6 | ACS2HER | 0.6674 ± 0.0004 | 3.0000 ± 0.0000 | 0.8455 ± 0.0021 |
| maze6 | ACS2HER values | 0.3333 ± 0.0004 | 2.0000 ± 0.0013 | 0.7998 ± 0.0022 |
| maze6 | ACS2HER values shortened | 0.2648 ± 0.0010 | 2.2055 ± 0.0031 | 0.8093 ± 0.0021 |
| maze6 | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.7235 ± 0.0022 |
| maze6 | Values p=2/3 | 0.6668 ± 0.0003 | 0.9995 ± 0.0010 | 0.7181 ± 0.0023 |
| maze7 | ACS2 | — | 1.0000 ± 0.0000 | 0.7160 ± 0.0015 |
| maze7 | ACS2ER | — | 2.9994 ± 0.0000 | 0.8445 ± 0.0018 |
| maze7 | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.8449 ± 0.0018 |
| maze7 | ACS2HER | 0.6672 ± 0.0004 | 3.0000 ± 0.0000 | 0.8426 ± 0.0021 |
| maze7 | ACS2HER values | 0.3340 ± 0.0005 | 1.9979 ± 0.0016 | 0.7937 ± 0.0021 |
| maze7 | ACS2HER values shortened | 0.2625 ± 0.0008 | 2.2124 ± 0.0025 | 0.8055 ± 0.0017 |
| maze7 | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.7254 ± 0.0020 |
| maze7 | Values p=2/3 | 0.6669 ± 0.0005 | 0.9994 ± 0.0014 | 0.7162 ± 0.0019 |
| woods14 | ACS2 | — | 1.0000 ± 0.0000 | 0.8577 ± 0.0018 |
| woods14 | ACS2ER | — | 2.9995 ± 0.0000 | 0.9548 ± 0.0018 |
| woods14 | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.9574 ± 0.0021 |
| woods14 | ACS2HER | 0.6679 ± 0.0004 | 3.0000 ± 0.0000 | 0.9497 ± 0.0022 |
| woods14 | ACS2HER values | 0.6666 ± 0.0004 | 1.0001 ± 0.0011 | 0.8543 ± 0.0019 |
| woods14 | ACS2HER values shortened | 0.2076 ± 0.0011 | 2.3772 ± 0.0032 | 0.9327 ± 0.0027 |
| woods14 | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.8636 ± 0.0017 |
| woods14 | Values p=2/3 | 0.6666 ± 0.0004 | 1.0001 ± 0.0011 | 0.8543 ± 0.0019 |
| mazema | ACS2 | — | 1.0000 ± 0.0000 | 0.8707 ± 0.0028 |
| mazema | ACS2ER | — | 2.9994 ± 0.0000 | 0.9704 ± 0.0023 |
| mazema | ACS2ER episodic | 0.0000 ± 0.0000 | 3.0000 ± 0.0000 | 0.9681 ± 0.0021 |
| mazema | ACS2HER | 0.6672 ± 0.0004 | 3.0000 ± 0.0000 | 0.9637 ± 0.0020 |
| mazema | ACS2HER values | 0.3339 ± 0.0004 | 1.9984 ± 0.0011 | 0.9361 ± 0.0027 |
| mazema | ACS2HER values shortened | 0.2194 ± 0.0012 | 2.3419 ± 0.0037 | 0.9497 ± 0.0016 |
| mazema | ACS2ER one update | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.8741 ± 0.0026 |
| mazema | Values p=2/3 | 0.6673 ± 0.0004 | 0.9980 ± 0.0013 | 0.8705 ± 0.0024 |

Counterfactual admissibility removes copies whose goals were already reached at the
transition start or whose transitions follow an earlier goal reach. Consequently its
realized share is 0.208--0.265 despite requested p=1/3, and fallback originals raise
full-step volume. Every-transition copies have nonzero already-reached and
after-counterfactual-end composition; the sampler reports them rather than silently
changing semantics. Route counters, done and reward composition and their original
counterparts are retained at every point in the raw rows and analysis JSON.

### Objective cost, population, memory and time

Purpose costs below are objective-query counts per replay draw, averaged over points
and twenty seeds. Scoring includes one reward and one reach query. Selection and
provenance are reach queries; ACS2ER one update forwards recorded outcomes and makes none. Logical
memory is a lower bound independent of process peak RSS. Population is the final
point mean ± SE; CPU is mean process CPU seconds over the twenty seeds. Woods14 fixed-p
cost displays reused main-grid work, not an additional allocation.

| Maze | Arm | Scoring / selection / provenance per draw | Final population | Final logical MiB | Mean process CPU-s | Mean peak RSS MiB |
|---|---|---|---|---:|---:|---:|
| maze4 | ACS2ER episodic | 2.000 / 0.000 / 2.950 | 925.6 ± 15.5 | 0.743 | 107.2 | 8.750 |
| maze4 | ACS2HER | 2.000 / 0.000 / 3.752 | 924.3 ± 19.6 | 0.744 | 109.6 | 8.758 |
| maze4 | ACS2HER values | 2.000 / 0.000 / 3.359 | 1013.5 ± 17.8 | 0.775 | 115.1 | 8.706 |
| maze4 | ACS2HER values shortened | 2.000 / 1.399 / 2.275 | 1030.2 ± 22.6 | 0.781 | 116.2 | 8.736 |
| maze4 | ACS2ER one update | 0.000 / 0.000 / 0.000 | 1126.5 ± 22.8 | 1.159 | 55.5 | 8.750 |
| maze4 | Values p=2/3 | 2.000 / 0.000 / 3.745 | 1116.8 ± 22.9 | 0.811 | 121.3 | 8.727 |
| maze5 | ACS2ER episodic | 2.000 / 0.000 / 4.427 | 1376.3 ± 24.1 | 0.859 | 183.3 | 8.805 |
| maze5 | ACS2HER | 2.000 / 0.000 / 6.083 | 1478.0 ± 27.9 | 0.896 | 218.1 | 8.832 |
| maze5 | ACS2HER values | 2.000 / 0.000 / 5.299 | 1538.2 ± 27.2 | 0.916 | 200.0 | 8.799 |
| maze5 | ACS2HER values shortened | 2.000 / 2.365 / 3.428 | 1495.8 ± 24.7 | 0.901 | 196.8 | 8.820 |
| maze5 | ACS2ER one update | 0.000 / 0.000 / 0.000 | 1769.3 ± 34.4 | 1.384 | 106.0 | 8.816 |
| maze5 | Values p=2/3 | 2.000 / 0.000 / 6.102 | 1759.7 ± 32.9 | 0.994 | 224.7 | 8.810 |
| maze6 | ACS2ER episodic | 2.000 / 0.000 / 5.390 | 1512.0 ± 30.1 | 0.893 | 204.1 | 8.812 |
| maze6 | ACS2HER | 2.000 / 0.000 / 8.235 | 1625.1 ± 31.1 | 0.934 | 240.6 | 8.828 |
| maze6 | ACS2HER values | 2.000 / 0.000 / 6.853 | 1669.2 ± 26.0 | 0.949 | 220.9 | 8.819 |
| maze6 | ACS2HER values shortened | 2.000 / 3.279 / 4.155 | 1653.8 ± 33.1 | 0.943 | 226.5 | 8.809 |
| maze6 | ACS2ER one update | 0.000 / 0.000 / 0.000 | 1845.2 ± 31.0 | 1.411 | 112.3 | 8.810 |
| maze6 | Values p=2/3 | 2.000 / 0.000 / 8.144 | 1843.0 ± 35.0 | 1.010 | 232.2 | 8.803 |
| maze7 | ACS2ER episodic | 2.000 / 0.000 / 5.392 | 1607.5 ± 34.8 | 0.927 | 224.1 | 8.815 |
| maze7 | ACS2HER | 2.000 / 0.000 / 8.040 | 1790.3 ± 35.2 | 0.992 | 272.3 | 8.788 |
| maze7 | ACS2HER values | 2.000 / 0.000 / 6.723 | 1905.2 ± 26.4 | 1.032 | 259.8 | 8.802 |
| maze7 | ACS2HER values shortened | 2.000 / 3.213 / 4.165 | 1721.8 ± 27.0 | 0.968 | 232.8 | 8.774 |
| maze7 | ACS2ER one update | 0.000 / 0.000 / 0.000 | 2014.8 ± 35.0 | 1.470 | 123.4 | 8.800 |
| maze7 | Values p=2/3 | 2.000 / 0.000 / 7.946 | 1949.8 ± 31.2 | 1.048 | 246.3 | 8.800 |
| woods14 | ACS2ER episodic | 2.000 / 0.000 / 9.211 | 255.4 ± 8.3 | 0.428 | 62.5 | 8.694 |
| woods14 | ACS2HER | 2.000 / 0.000 / 9.869 | 276.8 ± 5.7 | 0.436 | 73.0 | 8.690 |
| woods14 | ACS2HER values | 2.000 / 0.000 / 9.730 | 327.9 ± 12.4 | 0.453 | 70.0 | 8.701 |
| woods14 | ACS2HER values shortened | 2.000 / 3.632 / 7.769 | 271.4 ± 10.5 | 0.434 | 65.7 | 8.688 |
| woods14 | ACS2ER one update | 0.000 / 0.000 / 0.000 | 305.4 ± 8.9 | 0.870 | 29.2 | 8.681 |
| woods14 | Values p=2/3 | 2.000 / 0.000 / 9.730 | 327.9 ± 12.4 | 0.453 | 70.0 | 8.701 |
| mazema | ACS2ER episodic | 2.000 / 0.000 / 4.843 | 243.1 ± 10.3 | 0.457 | 33.4 | 8.650 |
| mazema | ACS2HER | 2.000 / 0.000 / 5.258 | 255.6 ± 9.6 | 0.461 | 37.4 | 8.654 |
| mazema | ACS2HER values | 2.000 / 0.000 / 5.087 | 271.4 ± 6.3 | 0.467 | 34.9 | 8.671 |
| mazema | ACS2HER values shortened | 2.000 / 1.883 / 3.996 | 266.2 ± 6.3 | 0.465 | 35.6 | 8.667 |
| mazema | ACS2ER one update | 0.000 / 0.000 / 0.000 | 286.6 ± 6.2 | 0.864 | 14.3 | 8.687 |
| mazema | Values p=2/3 | 2.000 / 0.000 / 5.280 | 279.4 ± 7.3 | 0.470 | 33.7 | 8.671 |

The largest population observed at registered points was 4164 (ACS2ER one update, Maze7), and
ACS2HER reached 4163. Maximum process peak RSS was 9048 KiB, below the 512 MiB node limit.
These are observations at finite budgets, not limits on future population growth.
Every point also reports train/evaluation wall time. Process CPU and training CPU
estimates are separate from allocated CPUTimeRAW used for the budget.

### Completed execution and artifact verification

| Batch | Runs | Rows | Allocated CPU-s | CPU-h |
|---|---:|---:|---:|---:|
| tuning | 120 | 980 | 18359 | 5.0997 |
| main-grid | 600 | 4900 | 82720 | 22.9778 |
| control-maze4_c5_pairs | 20 | 160 | 2887 | 0.8019 |
| control-maze5_c8_pairs | 20 | 160 | 4627 | 1.2853 |
| control-maze6_c10_pairs | 20 | 160 | 4772 | 1.3256 |
| control-maze7_c10_pairs | 20 | 160 | 5066 | 1.4072 |
| control-mazema_c9_pairs | 20 | 160 | 729 | 0.2025 |
| Earlier pilots and baseline identity regression | 48 | 392 | 5445 | 1.5125 |

All 820 new attempts across 41 arrays completed with exit code zero: 120 tuning,
600 main-grid and 100 matched controls, with 6680 physical rows. There were no
computational failures, retries, identity mismatches or STOP. Two test-only refusals
allocated no CPU and paused submission of the remaining suffix. The first refusal
did not preserve stderr; the later event recorded `AssocMaxSubmitJobLimit`. Durable
resume checks submitted only previously unsubmitted entries after queue space returned.
The initial combined main-grid admission bound was 59.2789 CPU-hours, including all
pilots, tuning spent, matched-control reservations and new main-grid hard limits.
Final allocation cost including earlier pilots is **124605 s = 34.6125 CPU-hours**,
with zero outstanding reservations. Accounting counts each allocation once, not its
batch/extern steps again. The inherited baselines are neither reallocated nor charged.

The two raw copies passed all 10040 SHA-256 checks, and terminal accounting plus every
required identity record was independently checked on the cluster and after pulling.
The analysis entry point reproduced selections, derived manifests, matched-control
reuse and exact archived crossings before accepting results. Final study roots are
`~/tu_runs/5/approved-her-study/` and `~/Desktop/tu-runs/5/approved-her-study/`; numerical
results, primary/paired CSV tables and scientific figures live in `analysis/`. The
Polish execution report stays there outside Git. `raw-files.sha256.json` records the
verified raw set; the final copy manifest also covers analysis and gate evidence.

Execution and analysis are tested in `experiments/grid/` and `experiments/her-variants/`.
Acceptance has 282 Rust tests; Python gate counts are 47/7/20/13/23/13/33 for tools,
random policy, baseline pilot, relabeling composition, grid, maze baselines and HER
variants. P9 columns 1--7 match all five committed benchmark rows. All six workspace
packages were cleaned before Clippy: the same 22 older warnings, none in new code.
At study acceptance, all workspace `src` trees, Cargo manifests and the lockfile were
byte-identical to the frozen measurement commit; later validation tests and tooling did
not rebuild that executable. The subsequent agent-layout move changes source locations,
module declarations, dependencies and imports while preserving the measured behaviour.
The fixed research horizon and marginal intervals support the stated comparisons;
they do not establish convergence, a learning ceiling or performance on other tasks.

### Validation choices for hindsight proportions and dose control

The [approved proportion registration](../experiments/hindsight-proportion/plan.json), SHA-256 `894596d2f792a2327ff5fd061c4344a17bcb96b01b9a96dd4f58a61a1e3a2888`, fixes four requested proportions and validation-only selection on seeds 42--46. Selection maximizes the within-seed mean over all registered points, then the mean over five seeds; scores within 1e-12 tie and smaller p wins. Each cell below is validation mean ± SE over those five seeds.

| Maze | 1/3 | 1/2 | 2/3 | 4/5 | Selected p |
| --- | --- | --- | --- | --- | --- |
| maze4 | 0.1972 ± 0.0105 | 0.2256 ± 0.0203 | 0.1802 ± 0.0046 | 0.1755 ± 0.0075 | 1/2 |
| maze5 | 0.1659 ± 0.0141 | 0.1735 ± 0.0080 | 0.1682 ± 0.0072 | 0.1775 ± 0.0060 | 4/5 |
| maze6 | 0.1857 ± 0.0073 | 0.1836 ± 0.0088 | 0.1712 ± 0.0066 | 0.1985 ± 0.0043 | 4/5 |
| maze7 | 0.1719 ± 0.0146 | 0.1704 ± 0.0063 | 0.1716 ± 0.0050 | 0.1725 ± 0.0107 | 4/5 |
| woods14 | 0.2152 ± 0.0054 | 0.2000 ± 0.0042 | 0.2292 ± 0.0208 | 0.2487 ± 0.0080 | 4/5 |
| mazema | 0.2789 ± 0.0114 | 0.2372 ± 0.0217 | 0.2172 ± 0.0215 | 0.2050 ± 0.0116 | 1/3 |

Descriptive across-maze validation means: 1/3: 0.2025; 1/2: 0.1984; 2/3: 0.1896; 4/5: 0.1963. These are not a second selection rule.

S denotes `acs2her_shortened`, H denotes `acs2her`, and E denotes `acs2er_episodic`. S@p* is the per-maze selection. Every following test estimate is mean ± SE over seeds 42--61. The primary view averages the registered points equally within seed; the final view uses only the last point. Budgets remain 2M interactions, 4M on Woods14, with complete-episode overshoot. These horizons do not establish convergence. Where p*=2/3, S@p* reuses S@2/3 and its selection contrast is omitted because the arms coincide.

| Maze | Selected p | S@p* primary | S@p* final | H@1/2 primary | H@1/2 final |
| --- | --- | --- | --- | --- | --- |
| maze4 | 1/2 | 0.2187 ± 0.0055 | 0.2725 ± 0.0116 | 0.2069 ± 0.0040 | 0.2608 ± 0.0088 |
| maze5 | 4/5 | 0.1643 ± 0.0029 | 0.2137 ± 0.0060 | 0.1368 ± 0.0035 | 0.1786 ± 0.0069 |
| maze6 | 4/5 | 0.1858 ± 0.0038 | 0.2511 ± 0.0088 | 0.1685 ± 0.0039 | 0.2450 ± 0.0076 |
| maze7 | 4/5 | 0.1740 ± 0.0033 | 0.2155 ± 0.0065 | 0.1583 ± 0.0031 | 0.2113 ± 0.0051 |
| woods14 | 4/5 | 0.2386 ± 0.0073 | 0.2605 ± 0.0134 | 0.1573 ± 0.0049 | 0.1640 ± 0.0084 |
| mazema | 1/3 | 0.2263 ± 0.0066 | 0.2644 ± 0.0116 | 0.1993 ± 0.0072 | 0.2489 ± 0.0145 |

Choosing p, primary marginal intervals: includes zero on maze4, maze5, maze6, maze7, woods14, mazema.

Selected shortened minus episodic replay, primary marginal intervals: positive on maze4, maze5, maze6, maze7, woods14, mazema.

Selected shortened minus original HER, primary marginal intervals: positive on maze4, maze5, maze6, maze7, woods14, mazema.

The shortened rule at an approximate dose match, primary marginal intervals: positive on maze5, maze6, maze7, woods14, mazema; includes zero on maze4.

Reducing the requested dose within original HER, primary marginal intervals: positive on maze4, maze6; includes zero on maze5, maze7, woods14, mazema.

Paired differences use the same twenty seeds, marginal 95% t(19) intervals with critical value 2.093024054408263, and no multiplicity correction. The following table contains every registered comparison in both views; it makes no success comparison with ACS2.

| Maze | View | Contrast | Difference ± paired SE | Marginal 95% CI |
| --- | --- | --- | --- | --- |
| maze4 | checkpoint mean | S@p* − S@2/3 | 0.0127 ± 0.0064 | [-0.0008, 0.0262] |
| maze4 | checkpoint mean | S@p* − E | 0.0461 ± 0.0078 | [0.0298, 0.0624] |
| maze4 | checkpoint mean | S@p* − H@2/3 | 0.0340 ± 0.0059 | [0.0216, 0.0464] |
| maze4 | checkpoint mean | S@2/3 − H@1/2 | -0.0009 ± 0.0063 | [-0.0140, 0.0122] |
| maze4 | checkpoint mean | H@1/2 − H@2/3 | 0.0221 ± 0.0061 | [0.0093, 0.0350] |
| maze4 | final point | S@p* − S@2/3 | 0.0349 ± 0.0162 | [0.0009, 0.0689] |
| maze4 | final point | S@p* − E | 0.0448 ± 0.0156 | [0.0120, 0.0775] |
| maze4 | final point | S@p* − H@2/3 | 0.0475 ± 0.0113 | [0.0238, 0.0712] |
| maze4 | final point | S@2/3 − H@1/2 | -0.0231 ± 0.0129 | [-0.0501, 0.0039] |
| maze4 | final point | H@1/2 − H@2/3 | 0.0358 ± 0.0139 | [0.0067, 0.0649] |
| maze5 | checkpoint mean | S@p* − S@2/3 | 0.0048 ± 0.0043 | [-0.0041, 0.0138] |
| maze5 | checkpoint mean | S@p* − E | 0.0533 ± 0.0050 | [0.0428, 0.0639] |
| maze5 | checkpoint mean | S@p* − H@2/3 | 0.0238 ± 0.0041 | [0.0152, 0.0324] |
| maze5 | checkpoint mean | S@2/3 − H@1/2 | 0.0227 ± 0.0042 | [0.0138, 0.0315] |
| maze5 | checkpoint mean | H@1/2 − H@2/3 | -0.0037 ± 0.0046 | [-0.0133, 0.0058] |
| maze5 | final point | S@p* − S@2/3 | 0.0081 ± 0.0068 | [-0.0062, 0.0224] |
| maze5 | final point | S@p* − E | 0.0680 ± 0.0103 | [0.0465, 0.0895] |
| maze5 | final point | S@p* − H@2/3 | 0.0218 ± 0.0080 | [0.0050, 0.0387] |
| maze5 | final point | S@2/3 − H@1/2 | 0.0270 ± 0.0074 | [0.0116, 0.0424] |
| maze5 | final point | H@1/2 − H@2/3 | -0.0133 ± 0.0088 | [-0.0317, 0.0052] |
| maze6 | checkpoint mean | S@p* − S@2/3 | -0.0005 ± 0.0053 | [-0.0115, 0.0106] |
| maze6 | checkpoint mean | S@p* − E | 0.0522 ± 0.0046 | [0.0424, 0.0619] |
| maze6 | checkpoint mean | S@p* − H@2/3 | 0.0293 ± 0.0035 | [0.0221, 0.0365] |
| maze6 | checkpoint mean | S@2/3 − H@1/2 | 0.0177 ± 0.0044 | [0.0086, 0.0269] |
| maze6 | checkpoint mean | H@1/2 − H@2/3 | 0.0120 ± 0.0039 | [0.0039, 0.0201] |
| maze6 | final point | S@p* − S@2/3 | 0.0059 ± 0.0105 | [-0.0161, 0.0278] |
| maze6 | final point | S@p* − E | 0.0700 ± 0.0147 | [0.0393, 0.1008] |
| maze6 | final point | S@p* − H@2/3 | 0.0419 ± 0.0099 | [0.0212, 0.0625] |
| maze6 | final point | S@2/3 − H@1/2 | 0.0002 ± 0.0092 | [-0.0189, 0.0194] |
| maze6 | final point | H@1/2 − H@2/3 | 0.0358 ± 0.0075 | [0.0201, 0.0515] |
| maze7 | checkpoint mean | S@p* − S@2/3 | 0.0015 ± 0.0034 | [-0.0057, 0.0087] |
| maze7 | checkpoint mean | S@p* − E | 0.0359 ± 0.0043 | [0.0269, 0.0450] |
| maze7 | checkpoint mean | S@p* − H@2/3 | 0.0164 ± 0.0032 | [0.0097, 0.0232] |
| maze7 | checkpoint mean | S@2/3 − H@1/2 | 0.0142 ± 0.0043 | [0.0051, 0.0232] |
| maze7 | checkpoint mean | H@1/2 − H@2/3 | 0.0008 ± 0.0035 | [-0.0065, 0.0081] |
| maze7 | final point | S@p* − S@2/3 | -0.0113 ± 0.0081 | [-0.0284, 0.0057] |
| maze7 | final point | S@p* − E | 0.0144 ± 0.0133 | [-0.0135, 0.0422] |
| maze7 | final point | S@p* − H@2/3 | 0.0079 ± 0.0082 | [-0.0092, 0.0249] |
| maze7 | final point | S@2/3 − H@1/2 | 0.0155 ± 0.0081 | [-0.0014, 0.0324] |
| maze7 | final point | H@1/2 − H@2/3 | 0.0037 ± 0.0067 | [-0.0102, 0.0176] |
| woods14 | checkpoint mean | S@p* − S@2/3 | 0.0052 ± 0.0130 | [-0.0221, 0.0324] |
| woods14 | checkpoint mean | S@p* − E | 0.0717 ± 0.0072 | [0.0566, 0.0868] |
| woods14 | checkpoint mean | S@p* − H@2/3 | 0.0737 ± 0.0080 | [0.0570, 0.0904] |
| woods14 | checkpoint mean | S@2/3 − H@1/2 | 0.0761 ± 0.0100 | [0.0552, 0.0971] |
| woods14 | checkpoint mean | H@1/2 − H@2/3 | -0.0076 ± 0.0050 | [-0.0181, 0.0029] |
| woods14 | final point | S@p* − S@2/3 | 0.0026 ± 0.0228 | [-0.0450, 0.0503] |
| woods14 | final point | S@p* − E | 0.0605 ± 0.0191 | [0.0205, 0.1005] |
| woods14 | final point | S@p* − H@2/3 | 0.0772 ± 0.0148 | [0.0463, 0.1081] |
| woods14 | final point | S@2/3 − H@1/2 | 0.0939 ± 0.0157 | [0.0611, 0.1266] |
| woods14 | final point | H@1/2 − H@2/3 | -0.0193 ± 0.0079 | [-0.0359, -0.0027] |
| mazema | checkpoint mean | S@p* − S@2/3 | 0.0026 ± 0.0110 | [-0.0204, 0.0257] |
| mazema | checkpoint mean | S@p* − E | 0.0289 ± 0.0086 | [0.0108, 0.0470] |
| mazema | checkpoint mean | S@p* − H@2/3 | 0.0272 ± 0.0104 | [0.0054, 0.0490] |
| mazema | checkpoint mean | S@2/3 − H@1/2 | 0.0243 ± 0.0102 | [0.0029, 0.0457] |
| mazema | checkpoint mean | H@1/2 − H@2/3 | 0.0003 ± 0.0102 | [-0.0210, 0.0216] |
| mazema | final point | S@p* − S@2/3 | 0.0167 ± 0.0175 | [-0.0200, 0.0533] |
| mazema | final point | S@p* − E | 0.0300 ± 0.0164 | [-0.0043, 0.0643] |
| mazema | final point | S@p* − H@2/3 | 0.0511 ± 0.0188 | [0.0117, 0.0905] |
| mazema | final point | S@2/3 − H@1/2 | -0.0011 ± 0.0239 | [-0.0511, 0.0489] |
| mazema | final point | H@1/2 − H@2/3 | 0.0356 ± 0.0177 | [-0.0015, 0.0726] |

The rule contrast S@2/3 − H@1/2 and dose contrast H@1/2 − H@2/3 add exactly to S@2/3 − H@2/3 for every seed and point, and for both reported means, in rational success arithmetic. The dose match is approximate; residual differences in realized copy shares remain part of the rule contrast. The intervals condition on the selected p and do not include selection uncertainty.

### Interaction thresholds and diagnostics at selected proportions

Threshold crossings use exact integer exhaustive success counts and rational means. A crossing is the first registered nominal point satisfying >= the archived baseline final mean, without interpolation. Null means that the threshold was not reached in this horizon. Both archived baseline means and all 24 registered baseline crossing checks reproduce exactly.

| Maze | ACS2 exact threshold | S@p* | H@1/2 | ACS2ER exact threshold | S@p* | H@1/2 |
| --- | --- | --- | --- | --- | --- | --- |
| maze4 | 527/1620 | null | null | 92/405 | 30000 | 30000 |
| maze5 | 523/2220 | null | null | 89/555 | 30000 | 100000 |
| maze6 | 253/888 | null | null | 739/4440 | 30000 | 30000 |
| maze7 | 1151/4320 | null | null | 259/1440 | 30000 | 100000 |
| woods14 | 15/76 | 10000 | null | 11/60 | 3000 | null |
| mazema | 49/180 | 30000 | null | 193/900 | 10000 | 30000 |

The next table reports final cumulative route shares, mean ± SE over twenty seeds. Copies and fallbacks divide by all draws; trivial, post-end, rewarded and wall shares divide by copies. All new and reused settings, tuning settings and pilot settings have both diagnostic views in the analysis exports. Historical unmeasured wall counters remain null.

| Maze | Arm | Copies | Fallbacks | Trivial | After end | Rewarded | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| maze4 | S@p* | 0.3917 ± 0.0004 | 0.1084 ± 0.0004 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.4431 ± 0.0001 | 0.2634 ± 0.0003 |
| maze4 | S@2/3 | 0.5192 ± 0.0004 | 0.1475 ± 0.0004 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.4435 ± 0.0001 | 0.2660 ± 0.0003 |
| maze4 | H@1/2 | 0.5001 ± 0.0001 | 0.0000 ± 0.0000 | 0.2662 ± 0.0006 | 0.3872 ± 0.0008 | 0.6167 ± 0.0004 | — ± — |
| maze4 | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.2707 ± 0.0004 | 0.3931 ± 0.0005 | 0.6193 ± 0.0003 | — ± — |
| maze5 | S@p* | 0.6239 ± 0.0006 | 0.1761 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3244 ± 0.0001 | 0.3393 ± 0.0002 |
| maze5 | S@2/3 | 0.5205 ± 0.0004 | 0.1462 ± 0.0004 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3240 ± 0.0001 | 0.3388 ± 0.0002 |
| maze5 | H@1/2 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2679 ± 0.0005 | 0.4388 ± 0.0009 | 0.5269 ± 0.0003 | — ± — |
| maze5 | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.2717 ± 0.0004 | 0.4443 ± 0.0006 | 0.5293 ± 0.0003 | — ± — |
| maze6 | S@p* | 0.6395 ± 0.0005 | 0.1605 ± 0.0005 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2832 ± 0.0001 | 0.3253 ± 0.0002 |
| maze6 | S@2/3 | 0.5358 ± 0.0004 | 0.1309 ± 0.0004 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2831 ± 0.0001 | 0.3239 ± 0.0003 |
| maze6 | H@1/2 | 0.5000 ± 0.0001 | 0.0000 ± 0.0000 | 0.2368 ± 0.0006 | 0.4314 ± 0.0008 | 0.4707 ± 0.0005 | — ± — |
| maze6 | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.2433 ± 0.0005 | 0.4391 ± 0.0007 | 0.4754 ± 0.0004 | — ± — |
| maze7 | S@p* | 0.6367 ± 0.0006 | 0.1633 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2831 ± 0.0001 | 0.3376 ± 0.0004 |
| maze7 | S@2/3 | 0.5312 ± 0.0004 | 0.1356 ± 0.0004 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2832 ± 0.0001 | 0.3365 ± 0.0003 |
| maze7 | H@1/2 | 0.5001 ± 0.0001 | 0.0000 ± 0.0000 | 0.2448 ± 0.0007 | 0.4415 ± 0.0010 | 0.4767 ± 0.0005 | — ± — |
| maze7 | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.2512 ± 0.0005 | 0.4504 ± 0.0007 | 0.4811 ± 0.0004 | — ± — |
| woods14 | S@p* | 0.5324 ± 0.0027 | 0.2676 ± 0.0027 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1810 ± 0.0003 | 0.5718 ± 0.0001 |
| woods14 | S@2/3 | 0.4426 ± 0.0025 | 0.2241 ± 0.0025 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1811 ± 0.0004 | 0.5716 ± 0.0001 |
| woods14 | H@1/2 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3846 ± 0.0009 | 0.6572 ± 0.0016 | 0.5102 ± 0.0007 | — ± — |
| woods14 | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.3831 ± 0.0011 | 0.6540 ± 0.0023 | 0.5089 ± 0.0009 | — ± — |
| mazema | S@p* | 0.2259 ± 0.0005 | 0.1075 ± 0.0005 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2947 ± 0.0002 | 0.4836 ± 0.0003 |
| mazema | S@2/3 | 0.4486 ± 0.0009 | 0.2181 ± 0.0009 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2951 ± 0.0002 | 0.4846 ± 0.0002 |
| mazema | H@1/2 | 0.5001 ± 0.0001 | 0.0000 ± 0.0000 | 0.3882 ± 0.0007 | 0.5704 ± 0.0015 | 0.5943 ± 0.0004 | — ± — |
| mazema | H@2/3 | 0.6667 ± 0.0000 | 0.0000 ± 0.0000 | 0.3914 ± 0.0005 | 0.5754 ± 0.0010 | 0.5960 ± 0.0003 | — ± — |

First-action estimate minus discounted actual return on the test block is reported separately for all, successful and failed pairs. Failed-pair means are recovered algebraically from all and successful pairs; an empty group remains unmeasured. These are descriptive diagnostics.

| Maze | Arm | All pairs | Successful pairs | Failed pairs | Knowledge | Classifiers |
| --- | --- | --- | --- | --- | --- | --- |
| maze4 | S@p* | 702.34 ± 10.36 | 33.75 ± 1.87 | 952.49 ± 0.56 | 1.0000 ± 0.0000 | 1016.3 ± 22.1 |
| maze4 | H@1/2 | 720.42 ± 7.81 | 37.45 ± 1.83 | 961.15 ± 0.51 | 1.0000 ± 0.0000 | 985.9 ± 18.8 |
| maze5 | S@p* | 769.58 ± 5.16 | 66.44 ± 2.31 | 960.53 ± 0.35 | 1.0000 ± 0.0000 | 1408.9 ± 23.3 |
| maze5 | H@1/2 | 788.33 ± 5.86 | 43.95 ± 3.38 | 949.81 ± 0.39 | 1.0000 ± 0.0000 | 1518.7 ± 22.1 |
| maze6 | S@p* | 728.08 ± 7.66 | 53.37 ± 1.99 | 954.11 ± 0.40 | 1.0000 ± 0.0000 | 1608.8 ± 19.1 |
| maze6 | H@1/2 | 726.16 ± 6.45 | 48.39 ± 2.85 | 945.71 ± 0.50 | 1.0000 ± 0.0000 | 1685.5 ± 25.0 |
| maze7 | S@p* | 760.83 ± 5.51 | 48.40 ± 3.46 | 956.20 ± 0.50 | 1.0000 ± 0.0000 | 1677.2 ± 30.1 |
| maze7 | H@1/2 | 755.85 ± 4.59 | 35.91 ± 2.42 | 948.67 ± 0.52 | 1.0000 ± 0.0000 | 1802.7 ± 29.3 |
| woods14 | S@p* | 690.89 ± 9.94 | 46.21 ± 9.92 | 916.05 ± 1.45 | 1.0000 ± 0.0000 | 267.9 ± 9.9 |
| woods14 | H@1/2 | 779.08 ± 7.32 | -2.43 ± 3.68 | 931.91 ± 1.37 | 1.0000 ± 0.0000 | 282.0 ± 8.9 |
| mazema | S@p* | 659.37 ± 9.82 | -15.47 ± 5.05 | 901.17 ± 1.09 | 1.0000 ± 0.0000 | 270.7 ± 7.8 |
| mazema | H@1/2 | 713.55 ± 13.22 | 7.43 ± 2.95 | 947.06 ± 0.83 | 1.0000 ± 0.0000 | 251.1 ± 4.9 |

Population numerosity, lower-bound logical bytes, process peak RSS, training/evaluation wall times and CPU time accompany every physical arm in the CSV/JSON exports. Objective calls are separated into scoring, selection and provenance, including admissibility work. Every hindsight setting in this proportion study performs three full learning steps per interaction; p changes the distribution of learned goals.

### Verified proportion allocations and reproducibility

| Purpose | Attempts | Allocated CPU seconds | Allocated CPU hours |
| --- | --- | --- | --- |
| pilot | 30 | 4784 | 1.328889 |
| tuning | 140 | 18864 | 5.240000 |
| control | 160 | 20721 | 5.755833 |
| test | 120 | 18080 | 5.022222 |

The single thirteen-root scope totals 62449 allocated CPU-seconds (17.346944 CPU-hours), including the 4784-second pilot and every failed attempt, within the approved 45-hour limit; no reservations remain. A transient SLURM allocation-metadata socket timeout stopped both Maze6 arrays; another stopped the MazeMA control before measurement. Together they cost 2165 CPU-seconds across 60 failed attempts. Their artifacts remain in the ledgers; retries use new attempt directories. All 90 saved partial scientific rows reproduce the successful retries bit for bit.

Completed new trajectories: 360; reused historical reference trajectories: 600. Conditional test manifests were derived from a saved selection recomputed from complete validation-only tuning. All 245 tuning 2/3 validation, learning and knowledge rows reproduce the admissibility archive before selection; seed-42 new settings reproduce the pilot, and test seeds 42--46 reproduce tuning on shared fields. The approved source and static musl binary stay at the pilot identities. The CLI integration test also asserts both agent name and admissibility and rejects a shortened-to-HER mutation.

The analysis lives in [`experiments/hindsight-proportion/`](../experiments/hindsight-proportion/README.md). Independent Fraction reconstruction checks the integer-count CSVs, paired errors and intervals, selection and exact thresholds. Raw artifacts, both verified copies, scientific figures and the Polish report live under `~/tu_runs/hindsight-proportion/` and `~/Desktop/tu-runs/hindsight-proportion/`, outside Git. No reference arm was rerun.

## Replay schedules and episode pass order

`acs2-agents::episodic_replay::ReplayPlan` adds `ReplaySchedule` and `ReplayOrder`
outside `Configuration`, `ReplaySample`, FIFO replay parameters and checkpoint
identity. The shared learner accepts it before the first interaction through
`set_replay_plan` or `with_replay_plan`. The measurement CLI and grid validators
accept explicit replay schedule or order settings only for `acs2her_shortened`
and `acs2er_episodic`, the agents measured with these axes. Every other agent is
refused during parsing or manifest validation, including explicit default values.
Constant schedule and independent draws are the defaults. Their original sampler
call, RNG stream, snapshots and row shape remain unchanged. ACS2, FIFO ACS2ER, VCP
and the multiplexer do not select these axes.

`ThreeToOne` uses the environment clock at the complete episode's end. An episode
ending exactly at T receives three draws per interaction; one ending after T receives
one for its entire length, including a straddling episode. Learning still uses the
end clock. The measurement CLI admits T=30000, 100000 and 300000. Switched rows add
both axis parameters and `draw_schedule` counters for early/late interactions and
the first late episode end. Interval rates are cumulative update differences divided
by cumulative actual-interaction differences, including the initial interval.

`Backward` selects each retained episode with equal probability, requests a single
copy goal with probability p and uses the existing episode goal distribution at
transition zero. Achieved-state duplicates retain their weights, and the preset's
admissibility rule and candidate filter apply. Each transition is checked under that
rule; the counterfactual rule keeps exactly the prefix ending at first arrival.
An empty goal distribution falls back to the original goal. Each admitted transition
is a full current-population learning step for the measured agents. A pass runs
from its final admitted transition to its first. The last pass is a backward suffix
if the remaining budget is shorter, so every completed real episode receives exactly
3L updates. The random-pass control
shuffles that same selected suffix with injected ChaCha stream9, independently of
sampler stream7. Per-pass requests/fallbacks/cuts and emitted/available transitions
are reported separately from per-draw copy counts. Snapshot evaluation includes the
new RNG and counters; evaluation remains read-only and greedy at preset epsilon0.8.

At the library boundary, episode passes support only `EveryTransition` (every
transition) and `CounterfactualEpisode` (counterfactual episode).
`Sampler::draw_pass` returns `SampleError::UnsupportedPassAdmissibility` with a
message naming these rules for `FromNonGoalState`, before sampling or accounting.
Pass goal selection applies admissibility at transition zero: on A → B → A,
`FromNonGoalState` excludes goal A because A is the start state, even though B → A
is a non-trivial copy retained by `relabel_episode`. The refusal leaves that
episode relabeler and independent transition draws unchanged. Shortened HER uses
`CounterfactualEpisode`; episodic ER uses `EveryTransition` with original goals only.
This guard was added after the measurements. No measured arm uses
`FromNonGoalState` passes, no measured behavior changes, and the corrected study's
measurement source remains `4166372` in its records.

`acs2-trajectory::Sampler::draw_pass` is additive. Episode-level goal selection and
provenance/cost accounting belong beside the existing transition sampler, and its
private route-counter recording cannot be reproduced faithfully by an agent-side
relabeling loop. `draw` and its configuration are unchanged. Pass failures count all
objective work but none of their samples; a final cut scores only emitted samples.
Selection and provenance work for choosing the goal and admitted indices is attached
once to the first emitted sample and included in cumulative purpose totals.

Uniform episode choice gives equal expected exposure per retained transition for
complete original-goal passes. Rows identify the rule as `uniform_episode_passes`;
the shared validator rejects the earlier length-weighted rule. Counterfactual
prefixes and the final budget cut still add goal- and position-dependent weighting.
C changes grouping and goals as well as order; its random-pass control shares them. Identical stores and sampler states produce
identical pass multisets and goals under either order, but policies and future
collected episodes may diverge. This is a backward replay intervention inspired by
[Lee, Choi and Chung (2019)](https://papers.nips.cc/paper_files/paper/2019/file/e6d8545daa42d5ced125a4bf747b3688-Paper.pdf);
it retains ACS2's beta0.05 instead of importing the paper's temporary target table
and diffusion construction. The two axes cannot be combined in this study.

The [schedule and order study](../experiments/replay-schedule-and-order/README.md)
uses shortened HER at the approved per-maze proportion selection and matched episodic
ER controls. `agent` keeps its thesis name; an `arm` annotation records proportion
and schedule/order. Default rows add no parameter or diagnostic fields. The shared
`grid/replay_schema.py`, `row_schema.py` and `collect.py` require exact registered
settings, axis parameter values and types, schedule counts, pass counts, full/values
update counts and zero inadmissible shortened copies. Mechanical manifest derivation
fixes the entire arm and point grid, and conditional test derivation recomputes the
saved validation-only selection. Unsupported agents, unregistered switches, orders,
extra settings and combined axes are refused. The plans and fixtures of preceding
studies remain unchanged.

The original sixty-run stage1 pilot and the corrected twenty-four-run pilot share
a twelve-hour allocation cap including reservations.
It includes all B settings and backward passes for both agents, shortened random-pass
and the default shortened identity setting, on six mazes at all registered points
and blocks. Default seed42 fields must reproduce the selected-p proportion test
archive in binary64 bits. That identity licenses reuse of five-seed validation-only
base tuning. The pre-results plan fixes 120 new validation-only screening runs,
independent per-axis choices with base-favoring ties, conditional twenty-seed tests,
paired marginal t(19) contrasts and exact inclusive thresholds in both test views.
All allocation roots share one scope; source, binary, operations, node, raw-artifact
and identity guards use the existing grid execution path. Stage1 stops after
registration and the external report; screening and test need explicit approval.

### Original replay pilot identity and superseded allocation forecast

These first-round measurements precede the uniform-episode correction. Its C
rows and forecast are superseded before screening; B remains the pilot identity
reference. The first-round archive and accounting remain unchanged.


The seed42 cost pilot completed all sixty trajectories in sixty first attempts,
with 490 rows, no failures and no outstanding reservations. Allocations used
5035 CPU-seconds (1.398611 CPU-hours) within the twelve-hour cap. All 49 default
shortened rows reproduce the approved selected-proportion test archive in binary64
bits across training, validation, test, learning and knowledge fields. Independent
node and pulled-archive checks agree. The measurement source remains `0a19f8e`;
the static musl binary SHA-256 is
`0d0f4d368668acf7943262d1c8298db0489cff40c6eefd70ad0252a63474cb9e`.
The new `fixtures/replay_schedule_and_order_regression.json` pins 108 rows: the
first two points of all fifty-four new setting/maze combinations. Earlier fixtures
retain their bytes. Proportion-study additions are test-only: inclusive exact
threshold ties, failed-attempt prefix identity and distinct dose-control crossings.

The superseded pre-screening [registration](https://github.com/lyskawson/acs2-rust/blob/d4011fcb79effaa972598ce5b6cb33470233ceea/experiments/replay-schedule-and-order/plan.json),
SHA-256 `3de02461064593d2d99ad98c3dcf95ad91f11ed2c7191f3c7bb369e49619f4e6`,
retains all three switch points and backward replay. Screening groups use pilot
costs only: sorted hard limits are partitioned into four to eight five-seed cells,
minimizing total reservations and favoring fewer arrays on equal costs. The five
resulting arrays contain 20, 30, 20, 30 and 20 jobs. Every scientific arm, seed,
point and block stays in the registered grid. Conditional tests use twenty-seed
arrays per arm; their saved selection must originate from a mechanically verified
screening manifest. Approval cannot replace the registered source, binary or preset.

| Purpose | Expected allocated CPU-h | Hard reservation CPU-h |
|---|---:|---:|
| Completed pilot | 1.398611 | 1.398611 |
| Validation screening | 2.638889 | 9.333333 |
| Conditional schedule tests, worst selection on every maze | 4.311111 | 16.000000 |
| Conditional order tests and controls on every maze | 11.583333 | 32.333333 |
| Total | 19.931944 | 59.065278 |

Doubling future expected cost while retaining the measured pilot gives 38.465278
CPU-hours. The proposed cumulative approval is sixty CPU-hours, covering the larger
hard bound. This is a one-seed cost forecast; every attempt and reservation still
faces the live admission check. The pilot's ten admissions all retained grant and
scheduler test-only evidence; their maximum bound was 9505 CPU-seconds, with at most
two active streams and a twelve-running-job hard bound. Screening and testing remain
pending explicit approval. The external report and per-maze/arm diagnostics include
all 490 checkpoint-interval update rates; no pilot success ranking selects settings.

### Uniform episode choice and corrected pilot

Episode passes now pick each retained episode uniformly; the row rule is
`uniform_episode_passes`. Full original-goal passes give every retained transition
the same expected exposure. Counterfactual prefixes and the final budget cut retain
their goal- and position-dependent weighting. The exact-cycle test with lengths one
and three gives six updates to each transition; restoring length-proportional choice
gives three and nine and fails the test. Other pass, goal, direction, volume and
shuffle-stream tests remain in place. The shared row validator rejects the old rule.

The corrected measurement source is `416637251460b91c771ffe9d8c3c503776c13986`;
the static x86_64 musl binary SHA-256 is
`ec99ead899f523e7e157e505b160a520f650ae439bee47e5cddeb7edb9ad4275`.
All twenty-four corrected pilot trajectories completed on seed42, six mazes and
all registered points and blocks. The six default trajectories reproduce 49/49
selected-proportion test rows in binary64 bits, including all learning and knowledge
fields. In those same allocations, the new measurement binary independently
reconstructed 72/72 original B fixture rows. No full B pilot was repeated.
The replay fixture replaces only its 36 C rows and updates header provenance;
all 72 B rows and their configuration metadata stay identical, as do the 31 other
fixture files. Its Rust tests separate unchanged B from corrected C.

An initial post-collection fixture check passed an unsupported full-block CLI
argument; full evaluation requires omitting the validation-only option. The shared
STOP ended six allocations before any C run. They cost 222 CPU-seconds. Their
37 available rows match both the proportion reference and the completed retry in
binary64 bits. The failed operation snapshot, registration, STOP, rows and accounting
remain sealed in their original directory; the corrected retry uses a new directory
and unchanged measurement binary. No learning identity mismatch occurred.

Both pilot rounds cost 8147 allocated CPU-seconds (2.263056 CPU-hours) in ninety
allocations: sixty original, six failed gate attempts and twenty-four completed
corrected trajectories. Outstanding reservations are zero. All fifteen admissions
retained grant and scheduler test-only evidence; the maximum admission bound was
13273 CPU-seconds, at most two streams and twelve running jobs. The original
1106-file inventory remains unchanged. Shared accounting accepts an explicit common
`accounting_root` and `immutable_batch_roots`: all original and failed allocations
stay charged without rewriting their sealed accounting. The exact revised scope
has 46 roots, a zero pilot offset, and mechanically derived future manifests.

The corrected [registration](../experiments/replay-schedule-and-order/plan.json),
SHA-256 `01d93796e56efeea2dc2b85e0264bc98dfaec4a16fe7cb08052fd0515f7b1f71`,
keeps screening, selection, conditional tests, references, contrasts, thresholds and
intervals unchanged. Only C's episode-choice description, measurement provenance,
its measured costs and cumulative accounting change. The expected cumulative cost
is 20.692222 CPU-hours; doubled future cost plus measured
pilot is 39.121389; hard reservations plus measured pilot
are 59.263056. The proposed cumulative limit remains
sixty CPU-hours, including both rounds and the failed attempts. Independent cost
reconstruction exhaustively checks the screening group optimum. Screening and test
have not started and require explicit approval of these revised plan bytes and limit.

## Validation choices and paired results for replay schedules and episode order

The user approved the exact [replay registration](../experiments/replay-schedule-and-order/plan.json),
SHA-256 `01d93796e56efeea2dc2b85e0264bc98dfaec4a16fe7cb08052fd0515f7b1f71`,
with sixty cumulative allocated CPU-hours including both pilots. All new rows use
measurement source `416637251460b91c771ffe9d8c3c503776c13986` and static musl binary
SHA-256 `ec99ead899f523e7e157e505b160a520f650ae439bee47e5cddeb7edb9ad4275`.
The binary was verified before and after execution and was not rebuilt.

All 120 validation-only screening runs completed on seeds42--46. The base candidate
reuses the proportion study's validation-only tuning at the saved per-maze p.
Selection averages registered checkpoints within seed, then five seeds. Candidates
within 1e-12 of the maximum tie; base wins such ties, otherwise the earlier
registered setting wins. MazeMA's two highest schedules tie exactly.

| Maze | Saved p | Selected B switch | Selected C |
|---|---:|---:|---|
| Maze4 | 1/2 | 30000 | Base |
| Maze5 | 4/5 | Base | Base |
| Maze6 | 4/5 | Base | Base |
| Maze7 | 4/5 | Base | Base |
| Woods14 | 4/5 | 30000 | Base |
| MazeMA | 1/3 | 100000 | Base |

The saved choices were re-derived from complete screening rows before conditional
manifests were admitted. Six twenty-seed B arms then completed: shortened HER and
episodic ER with the same selected schedule on Maze4, Woods14 and MazeMA, all three
blocks. No C tests or B tests on Maze5--7 were allocated. Backward order did not win
this five-seed validation choice; no twenty-seed inference about its effect or its
random-pass control follows. The intervention remains the registered ACS2 variant
inspired by EBU, without temporary targets or a diffusion coefficient.

Let S be shortened HER at the saved p, E episodic ER, and X the selected schedule.
The primary view is each seed's mean test success over registered checkpoints; the
second view is its final test point. The following paired differences use seeds42--61
and marginal 95% t(19) intervals with critical value 2.093024054408263 and no
multiplicity correction. Intervals condition on the saved validation selection.
Values are success fractions; brackets give the interval. Full SE and exact seed
scores are exported beside the report.

| Maze | View | S_X - S | E_X - E | (S_X - S) - (E_X - E) | S_X - E_X |
|---|---|---:|---:|---:|---:|
| Maze4 | Primary | +0.001003 [-0.005057, +0.007063] | -0.003858 [-0.008960, +0.001244] | +0.004861 [-0.003422, +0.013144] | +0.050965 [+0.036188, +0.065741] |
| Maze4 | Final | -0.001543 [-0.026883, +0.023797] | +0.007716 [-0.011513, +0.026945] | -0.009259 [-0.036173, +0.017655] | +0.035494 [+0.010768, +0.060219] |
| Woods14 | Primary | +0.001949 [-0.010737, +0.014636] | +0.006920 [-0.000156, +0.013996] | -0.004971 [-0.018745, +0.008803] | +0.066764 [+0.049495, +0.084033] |
| Woods14 | Final | +0.020175 [-0.013760, +0.054110] | -0.004386 [-0.041953, +0.033182] | +0.024561 [-0.021993, +0.071115] | +0.085088 [+0.042110, +0.128065] |
| MazeMA | Primary | +0.004028 [-0.002499, +0.010555] | +0.000556 [-0.008146, +0.009257] | +0.003472 [-0.008109, +0.015053] | +0.032361 [+0.014228, +0.050494] |
| MazeMA | Final | +0.004444 [-0.030394, +0.039283] | -0.006667 [-0.034512, +0.021179] | +0.011111 [-0.026236, +0.048458] | +0.041111 [-0.003049, +0.085271] |

Every S_X - S, E_X - E and interaction interval contains zero in both views.
The data therefore do not confirm a schedule gain or a gain specific to hindsight.
The positive primary S_X - E_X intervals on all three tested mazes describe the
remaining hindsight advantage under matched schedules; they do not attribute that
advantage to the schedule. Final S_X - E_X intervals exclude zero on Maze4 and
Woods14, while MazeMA includes zero. These tests do not establish equivalence.

Threshold crossing uses the exact rational mean over twenty test seeds, inclusive
at equality, at the first registered checkpoint and without interpolation. Thresholds
are the registered archived final ACS2 and ACS2ER means, not newly estimated arms.

| Maze | S_X reaches ACS2 final threshold | S_X reaches ACS2ER final threshold |
|---|---:|---:|
| Maze4 | Not reached within budget | 30000 |
| Woods14 | 10000 | 3000 |
| MazeMA | 30000 | 10000 |

The MazeMA ACS2 crossing is an exact tie. Every other success comparison with ACS2
would be post hoc; none is used as a registered performance contrast here.

The realized final update rates for shortened HER are 1.029998, 1.014995 and
1.099997 on Maze4, Woods14 and MazeMA, versus 3 for the base. Matched ER rates differ
only through real episode boundaries. These schedules reduce cumulative update
volume by about 65.67%, 66.17% and 63.33%, respectively. Every checkpoint interval
is exported from differences of actual counters, including episodes straddling T.
The realized shortened copy shares are 0.391800, 0.534259 and 0.225931, respectively;
zero trivial or post-counterfactual-end copies are observed. ER has zero copies.
C screening reports per-pass requests, fallbacks, available/emitted steps and cuts
separately from update-level shares; its approximately p-valued pass coin does not
imply an update-level copy share of p.

At the final point, selected shortened populations average 1017.75, 268.25 and
270.70 classifiers, with known logical memory lower bounds of about 0.815, 0.454
and 0.489 MB. Test first-action estimate minus return averages 703.12, 677.93 and
653.44 for all pairs; successful and failed pair groups are exported separately.
These descriptive diagnostics do not show removal of value overestimation and are
not registered inferential contrasts. Knowledge is one at these points; that finite
measurement is not a claim of value convergence. RSS, train/evaluation wall time,
process CPU time and allocated time are separate measurements.

| Allocation purpose | Allocations | Allocated CPU-s | Failures |
|---|---:|---:|---:|
| Both pilots, including stopped identity-gate attempts | 90 | 8147 | 6 |
| Validation screening | 120 | 9930 | 0 |
| Conditional B tests | 120 | 3812 | 0 |
| Total | 330 | 21889 | 6 |

Total allocated cost is 6.080278 of 60 CPU-hours, with zero reservations and no new
failures or retries. All 26 admissions retain grant and scheduler test-only proof;
one accounting scope charges all roots exactly once. Execution used at most two
streams and a forty-running-job hard bound, without background orchestration,
leases or host pinning. The measurement clone and binary remained frozen.

All identity gates pass in binary64 bits: 196 seed42 screening rows against the
appropriate pilots, 50 seed42 test rows against the first B pilot and 125 validation
rows for shortened test seeds42--46 against screening. The corrected default pilot
retains its 49-row proportion identity and the new binary's 72-row B fixture check.
The 480 full historical reference trajectories and thirty validation-only base
trajectories are reused without allocations. Archived names resolve through
`experiments/grid/agent_names.json`. Original pilot inventories, both failed and
completed attempts, and the corrected pilot's frozen snapshot remain intact.

Shared paired-statistics helpers and the study's analysis/verification modules
export integer counts, exact seed scores, all 24 paired comparisons, six crossings,
30 screening cells with SE, 6623 checkpoint intervals and population/copy/value/cost
diagnostics. An independent export validator reconstructs the results from counts
and checkpoint metrics. Tests cover exact ties, paired covariance, conditional C
contrasts, final-only diagnostics and online updates in interval rates. Five applied
analysis mutations are rejected. Gates pass with 339 Rust tests, 348 Python tests,
unchanged P9 columns1--7 and 22 existing clippy warnings with none added.
Raw rows, two verified archive copies, thirteen CSV exports, PNG/PDF figures and
the Polish report remain outside Git under the registered replay study roots.

## Value consistency prioritization with independent hindsight heads

`acs2-agents/src/acs2vcp/` owns ACS2VCP, its separate
`ConsistencyConfiguration`, exact priority calculations and test-only reference adapter.
The configuration contains head count, integer temperature, reward scale and the existing
`acs2her::HindsightConfiguration` (copy update, admissibility, proportion). It adds no core
configuration, replay-sample or checkpoint field. Measurement exposes only four named
presets: `acs2vcp_k2`, `acs2vcp_k4` (positive T, default 1) and
`acs2vcp_k2_uniform`, `acs2vcp_k4_uniform` (T=0). All four use full copies,
future goals, every-transition admissibility and p=2/3. Values-only and shortened copies
are implemented as independent hindsight choices and checked against HER, but have no
registered measurement name. K=1 is an identity check, without a research run name.

Each head owns a separate population, random source, environment/update counts and
episode count. Episode e is played epsilon-greedily by head e modulo K on s joined with
the real goal. One shared raw trajectory store receives the episode; capacity, warmup
and three replay draws per interaction are the unchanged thesis preset. After insertion,
the acting head alone learns 3L samples. Every sample is drawn before any of these learning
steps. Originals get the shared full replay step; copies follow the configured full or
values-only HER step, with no sample-dependent learning rate. Head zero uses stream 1,
additional heads use 8/9/10, the existing sampler uses 7 and acceptance uses 12.

For a fixed end-of-episode ensemble, let q(x) denote the existing hindsight proposal
distribution over retained transition, route and selected goal. The value of each head is
`MaxFitnessBootstrap` on that sample's action set: the maximum fitness of change-anticipating
classifiers, or zero. The priority uses population variance v of these K values. Define
B = reward_on_reach squared / 4 = 250000, epsilon=1e-6 and w(x)=(B-v(x)+epsilon)^T.
Rejection sampling proposes x from q and accepts with a(x)=w(x)/(B+epsilon)^T.
The accepted law is exactly q(x)w(x)/sum_y q(y)w(y) in real arithmetic: summing over the geometric number
of preceding rejections cancels the common envelope. There is no finite materialized HER
buffer, resampling approximation, stale priority or importance correction. Both routes
are prioritized. The expected proposals per accepted draw are 1/E_q[a] at each frozen
ensemble; cumulative realized proposals/draw and acceptance are reported separately.

The machine implementation has two precision limits. Locked rand 0.8.6 implements a
Bernoulli coin with an integer threshold `floor(a * 2^64)`. A positive acceptance below
2^-64 therefore never accepts; at T=24 this starts above variance 210627.4672. At the
other end, a positive variance no greater than half an ulp of B, 2^-36, can make `B-v`
round to B. Acceptance then becomes exactly one and skips the coin. K=1 and T=0 are
unaffected: their acceptance is analytically one, so their pinned identities remain exact.

The final cumulative summaries of the 240 selected prioritized runs contain 1858105357
proposals and 989836822 acceptance coins. Their measured breakdown is:

| Proposal category | Count | Share of all proposals |
| --- | ---: | ---: |
| Exact zero variance | 863256317 | 46.458954211% |
| Positive variance with acceptance rounded to one | 5012218 | 0.269748859% |
| Variance at least 218750, certainly below the coin's probability resolution | at least 34223306 | at least 1.841838832% |

Of the rounded-to-one proposals, 4573564 occupy the positive logarithmic bin through
1e-12 and 438654 the bin through 1e-9. No accepted proposal occupies an equal-width
bin above the eighth. Bin-count upper bounds on expected acceptance-decision
discrepancies from real arithmetic are below 1.9e-12 for the probability floor,
4.3e-8 for rounding to one and 5.4e-11 for integer-threshold truncation of the coins.
The floor bound uses the three highest equal-width bins and, for each, the smaller
of 2^-64 and acceptance at its lower edge; this gives the tighter bound 5.509e-13.
The rounding bound is `24 * (4573564 * 1e-12 + 438654 * 1e-9) / (B+epsilon)`;
the coin-truncation bound is `989836822 / 2^64`. These are bounds on machine effects,
not evidence for a cause of the measured success or disagreement differences.

The fixed B avoids a running maximum discovered only after earlier samples have already
been accepted. Popoviciu's bound holds because qualities and value estimates stay in
[0,1] and [0,1000], respectively: the constructor validates beta/gamma, initial values
and reward scale, and proposals require zero nonterminal reward and terminal positive
reward within that scale. Every queried head value is checked against it. Research
temperatures are integers 0..24, computed by repeated multiplication. This range keeps
both raw priorities and their ratio finite and positive even at v=B; no logarithmic or
platform-dependent power routine is used. Underflow, invalid scales and a million
consecutive rejected proposals abort loudly without yielding an unprioritized fallback.
This explicit operational guard stops a pathological run; it does not cap a completed
draw or silently change its distribution. Acceptance one consumes no random coin. For
K=1, variance is analytically zero without value queries; at T=0 all proposals are accepted
in sampler order. T=0 makes no training value query, records no proposal/accepted
variance or candidate-temperature curve, and consumes no acceptance randomness. Its
learning remains identical; unused priority queries are removed from both independent
training counters. The measurement adapter counts the avoided classifier tests arithmetically
from the pre-episode head sizes and accepted volume, without forming a match set.

Priority calculation is immutable over every head, store and sampler. Proposal/acceptance
statistics record the work separately. Accepted routes describe actual learning samples;
objective calls include all proposals and retain scoring/selection/provenance attribution.
The proposal routes are emitted beside accepted routes. Rows add variance moments,
minimum, maximum, a sixteen-bin histogram on [0,B], B, acceptance probabilities, counts
and candidate-temperature acceptance sums, without altering existing arms' rows.
Prioritized multi-head arms also add a positive logarithmic histogram beside each existing
sixteen-bin summary. Exact zeros have their own count; positive upper bounds are
1e-12, 1e-9, 1e-6, 1e-3, 0.01, 0.1, 1, then powers of two through 131072, and 250000.
Bins exclude their lower bound and include their upper bound. This resolves the pilot
range while retaining every existing prioritized floating field and bin.
The independent core match counter must satisfy
`formations = environment_steps + 3*full + 2*values_only + priority_value_queries`.
Each priority value query forms exactly one match set. Tests check this identity and
the head-specific interaction/update totals rather than inferring them from preset U.

Evaluation resets the evaluation RNG separately for each head, uses its own BestAction
with thesis epsilon still 0.8, and reports mean success over all heads. Every evaluation
block also contains the complete per-head evaluation fields; knowledge is averaged over
heads and recorded per head. Existing population and population-memory fields sum every
head. The additive ensemble payload contains each head's population, numerosity, marks,
logical bytes, knowledge, updates and stream, plus mean populations and total known bytes.
The raw store is counted once. Unused capacities and allocator overhead remain excluded;
the largest transient accepted batch is reported separately. Environment interactions,
update applications, priority value queries, objective calls, memory and train/evaluation
wall time are separate measurements. Read-only checks snapshot all heads, clocks, raw
history, sampler and acceptance streams, routes, counters and the measurement sidecar.

Every evaluated block adds immutable head disagreement for every multi-head arm,
including T=0. The fixed reference set contains the existing non-identity knowledge
transitions whose source/goal pair belongs to that evaluation block, with equal weight
per transition. Knowledge itself keeps its previously registered universe. The diagnostic
reports population-variance moments, the existing sixteen equal bins, the logarithmic
bins and exact-zero share, nearest-rank p25/p50/p75/p90/p99, and maximum. It makes
K times the reference-count value queries with the training counters paused; attempting
it in an active training counter scope fails. Neither learner nor evaluation random
streams are read or advanced. Queries, reference/variance temporary payload and elapsed
evaluation time remain outside training cost. Additional fixed histograms live in the
measurement adapter, preserving the old agent/header memory fields; additive fields report
the adapter bytes and the combined agent/measurement lower bound.

No importance weights are applied. The predecessor computes inverse-probability weights
and discards them; Xu's normalized-priority loss weight adds selection bias rather than
inverting it. ACS2 also shares beta between quality and reward learning. Preference for
consistent experiences is the mechanism measured here, with its bias a stated limitation.
This implementation differs from Xu's current materialized-buffer maximum and Zemlo's
running maximum, independently represented in the differential below.

The private `pyalcs_differential.rs` mode alone implements the reference whole-action-set
maximum, population variance, running maximum, raw priority, normalized buffer probability
and one V10 learning round followed by unique-sample priority updates. The fixture dumper
in `baseline/dump_vcp_differential.py` instruments the unmodified locked reference. Its
1000 cases cover K=1/2/4, T=0/1/2/4, 6996 full applications, 3474 priority refreshes,
duplicates, undrawn stale entries, covering, expected/unexpected ALP and random mark choices.
Raw priority and complete population fields use the P11 absolute 1e-9 tolerance. Cases
with T>1 use rewards 0/1 to keep raw powered values within this absolute tolerance;
T=0/1 also cover reward 1000. GA/PEE are disabled and theta_i=0 excludes the known deletion
skip hazard; no classifier deletion occurs. Selection indices are supplied to isolate the
learning/priority round from NumPy's random generator. It does not validate NumPy sampling,
unused weights, goal-blind exploration, K episodes per trial, head-zero metrics or
exploitation learning. Research constructors and CLI cannot select this mode.

Independent small-store enumeration checks future proposal masses, duplicate-goal weights,
original fallback, both used admissibility rules and proportions 0, 1/3, 2/3 and 1,
against accepted frequencies and the inverse-acceptance cost. K=1 at T=0 and T=24 reproduces
96 pinned HER/control rows across all six mazes, including all learning, evaluation and
knowledge fields. The only excluded fields are provenance/timing and VCP-only identity
or additional diagnostics. Separate defect tests cover joined goals, change anticipation,
independent heads/streams, acting rotation, joint budgets, greedy ensemble evaluation,
frozen priorities, unweighted full/values steps and the match-count identities.

### Validation checks, pilot costs and approved comparison protocol

Clean measurement `79648424076144c77a3a87acf87418bb61aa7c42`, musl binary SHA-256
`c2478eb60caad34a5bdcc949b77018c329c4fbcdbd8629b60ca7dcb87c2fb6fa`, supplies the
initial checks. Sequential validation-only checks completed all 180 runs: six mazes,
seeds 42--46, K=2/4 at T=1/24 and both T=0 controls, with points 1k/10k/20k.
All 540 rows pass the joint interaction/update/match identities. This is an operational
check, without a performance ranking or test-block analysis. Hindsight settings remain
full copies, every transition and p=2/3.

The first cluster allocation group measured Maze4, seed 42. Both K=2 arms completed
2M interactions; both K=4 arms reached the 1M point but hit the 449-second process
watchdog before the 2M point. The four allocation CPUTimeRAW values are 283, 451, 295
and 451 seconds: 1480 seconds (0.411111 CPU-hours), including 902 seconds in failed
attempts. After explicit user authorization, the twenty dependent pending jobs were
cancelled with zero allocation cost. STOP is retained. This was an undersized process
limit, not evidence of a learning ceiling.

`prepare_recovery.py` freezes separate operational manifests with one maze and one K
per part, at most two jobs, and longer per-maze/head limits. Its shared accounting
scope includes the immutable initial ledger and every potential recovery part, so
failed allocations remain charged and completed K=2 Maze4 runs are reused. A separate
STOP preserves the original failure record. The second temperature is admitted by
complete maze pairs in a fixed cost-pilot order, within the same five-hour bound.
The archive verifier charges every terminal allocation, including failures and
cancellations, verifies all raw hashes, and requires interrupted prefixes to agree
with complete retries. `pin_pilot.py` derives the portable regression fixture only
from this independently audited inventory.

The completed pilot has **34 successful trajectories and 278 validation rows**:
all six mazes at T=1 and both T=0 controls, and both K values at T=24 on Maze4,
Maze5, Maze7, Woods14 and MazeMA. Woods14 has nine registered points; the others have
eight. The second temperature on Maze6 was not admitted: already used allocations
plus its two registered limits (1080 and 1680 seconds) exceeded the 18000-second
authorization even after releasing all outstanding reservations. The immutable
decision records that omitted scope without reducing any interaction budget.

Allocation CPUTimeRAW, seconds, for successful selected trajectories:

| Task | K=2, T=1 | K=4, T=1 | K=2, T=0 | K=4, T=0 | K=2, T=24 | K=4, T=24 |
|---|---:|---:|---:|---:|---:|---:|
| Maze4 | 283 | 446 | 295 | 460 | 203 | 431 |
| Maze5 | 479 | 833 | 453 | 905 | 458 | 871 |
| Maze6 | 469 | 916 | 477 | 899 | not admitted | not admitted |
| Maze7 | 548 | 1064 | 521 | 979 | 484 | 1038 |
| Woods14 | 125 | 195 | 132 | 199 | 137 | 296 |
| MazeMA | 58 | 117 | 58 | 110 | 68 | 132 |

All **56 allocations** are accounted for: 34 completed, two failed and twenty
cancelled. Including the failed attempts, the pilot used **16041 seconds =
4.455833 CPU-hours**, with zero remaining reservations. The largest admission bound
was 17992 seconds. Every submission checked the shared grant and test-only schedule.
All 874 source files were independently checksum-verified after transfer; the full
raw archive and derived summaries are retained on the cluster and locally.

At final points, cumulative mean proposal variance spans 69.743--759.568 at T=1
and 5036.500--23874.746 at T=24. Realized acceptance spans 0.996934--0.999723 and
0.827010--0.962502 respectively; proposals per draw span 1.000277--1.003075 and
1.038959--1.209175. The bound stays 250000 at every point. The archived T=0 pilot queried values for diagnostics despite accepting every
proposal. The revised control removes that cost and measures disagreement only during
evaluation; the immutable pilot retains its original counters. Full per-point moments, histograms,
accepted/proposal routes, objective costs, per-head success/knowledge/population,
memory and times remain in the verified archive. These one-seed operational
measurements do not rank policies or establish convergence.

`fixtures/vcp_pair_regression.json` pins the two earliest points of all 34 selected
pilot trajectories (68 validation rows). Coverage guards require all six first-temperature
mazes and controls and both K values for every declared second-temperature maze.
Every portable floating field
uses binary64 bits. Inline type headers have two measured native layouts: head/agent
without store headers of 376/1832 bytes on the laptop and 384/1856 on the musl build.
The fixture factors those separately, accepts only these measured layouts, and checks
the remaining row plus reconstructed native memory fields bit for bit. The revised
comparison names exactly six changed control paths: training match formations, training
classifier-perception tests, priority value queries, proposal variance, accepted variance
and candidate acceptance sums. The last three become null; the first three remove
exactly the unused queries. All other existing control fields, all existing prioritized
fields and the 96 one-head HER identity rows remain bit-identical. The fixture bytes
are unchanged. Direct differing-head tests now require first-action values 100/300
to average to 200 and knowledge 1/0.5 to average to 0.75. It does not
pretend that compiler/target-dependent inline storage is identical across targets.
Classifiers, marks, raw storage and all learning/evaluation/knowledge fields agree in
the shared 1k/10k cross-platform check.

The test-only K=1 adapter declares the same greedy policy identity as HER, in addition
to matching all numeric fields. Mutation checks found that structural `Classifier`
equality alone omitted reward/quality statistics in the initial unweighted-step test.
Those checks now compare the complete classifier state. Nine Rust mutations are caught:
whole-action-set value, sample variance, a probability-one coin, an extra exponent,
head-zero acting, weighted learning, learning between priority draws, head-multiplied
draw volume and head-zero evaluation. Both shared-tooling gaps also have failing
mutation checks: removing the committed baseline-registration comparison and allowing
substituted measurement identities. All mutated sources are restored afterwards.

The experiment-specific code in `experiments/value-consistency/` supplies exact
head-averaged rational success/threshold calculations, paired seed summaries in both
registered views, the priority-only pilot acceptance curves, a deterministic control-work
calibration, a doubled forecast with actual batch reservations, and the draft builder.
The historical pilot identity is frozen separately in `pilot-measurement.json`; the
current clean source/binary identity belongs to `measurement.json`. Archive validation
continues to audit the original pilot without rewriting its registrations or counters.
`pilot_equivalence.py` checks full pilot-overlapping rows with only the documented
control-cost changes, additive diagnostics, and measured native header reconstruction.
The execution adapter accepts the fixed grid only for approved registration SHA-256
`9428773fa7861f6102fdccb165ae711b597d1fd61a9e644f8becb17399ebf4eb`
and its explicit 110 allocated CPU-hour approval, including every pilot attempt.

The immutable approved artifact retains the filename `plan-draft.json`. It includes all four arms, six mazes and seeds
42--61: prioritized K=2 and K=4 at fixed T=24, and both uniform controls at T=0.
There is no tuning and no automatic sixty-hour cost trigger. Across 1..24 the
pooled pilot acceptance curves remain at least 0.90 and cannot reach the original
3/4, 1/2 or 1/4 targets. T=1 accepted 99.69--99.97% of proposals, effectively repeating
the uniform control; T=24 is the strongest prioritization in the registered range. This choice
precedes the final results. The user confirmed full copies, every transition, future
and p=2/3 on 2026-10-16; the existing approved full-update HER arm is the reference.

The fixed grid has 480 runs, all three evaluation blocks, all registered budgets and
points, and nine comparisons in both views: VCP minus control at each K; VCP and
control minus HER at each K; VCP minus episodic replay at each K; and VCP K=4 minus
K=2. It reuses the approved HER and pair-baseline references, exact thresholds, and their
threshold-crossing checks. Seed-42 grid rows must reproduce every overlapping pilot
learning/evaluation/knowledge field; controls follow the zero-query identity. Maze6
T=24 has no pilot identity oracle and is explicitly excluded from that claim.

`calibrate_controls.py` runs the two revised controls sequentially for a short local
seed-42 check on all six mazes, at the registered 1k/3k/30k points. Its classifier-test
ratio to the same pilot point scales each control's expected cost, while every control
limit stays at least its original pilot-derived size. Maze6 T=24 uses the T=1 cost
scaled by the largest observed T=24/T=1 allocation-CPUTimeRAW ratio on the other five
mazes, separately for each K. Additional evaluation work for all blocks is budgeted
from their fixed transition/pair counts and pilot classifier-test cost. Hard reservations
charge every actual twenty-job batch at its shared maximum limit. The requested limit
is the larger of the doubled forecast including every pilot attempt and that hard bound,
rounded up to five CPU-hours. The user approved 110 hours for the fixed grid and
all pilot attempts; there is no tuning allocation.

The revised clean measurement is `82c08b5a89a63878fddfb76be8d5e25d0ae17a41`, with
locally cross-built musl SHA-256
`0c8dcb9c539462f9b84800519237a24e34c49e4d81b70a79a17cae0d7a98816d`.
The short control calibration completed twelve sequential runs and 36 rows in 85.65
seconds. All 1k/3k/30k pilot-overlapping learning/evaluation/knowledge fields agree.
Classifier-test cost ratios span 0.625034--0.625102 for K=2 and 0.454524--0.454707
for K=4. `control-work-calibration.json` pins these deterministic ratios and the raw
checksums; none is a timing ratio or a policy ranking.

Maze6 T=24 is estimated from the T=1 pilot with same-K maximum allocation ratios
68/58 = 1.172413793 (MazeMA, K=2) and 296/195 = 1.517948718 (Woods14, K=4).
Including separately budgeted additional evaluation, the expected body/allocation
seconds are 554.067/561.476 and 1404.236/1418.721. Their hard run limits are 15 and
36 minutes. Every control keeps its previous pilot-derived grid limit.

| Arm | Expected grid CPU-hours | Hard first-attempt reservations, hours |
|---|---:|---:|
| K=2, T=24 | 10.774141 | 18.000000 |
| K=4, T=24 | 23.622933 | 36.666667 |
| K=2, T=0 | 6.974226 | 17.666667 |
| K=4, T=0 | 9.458912 | 31.333333 |

The expected 480-run grid cost is **50.830212 hours**. Twice that forecast plus all
16041 pilot allocation seconds is **106.116258 hours**. Actual twenty-job batches
reserve 373200 seconds; with the pilot the hard bound is **108.122500 hours**.
The approved ceiling is **110 cumulative CPU-hours**.
This is a forecast from one seed, a short work calibration and an unmeasured Maze6
second temperature; the new training histogram overhead has not been timed separately.
The unchanged control limits, 1.5-body-plus-30-second run margins, doubled estimate,
STOP and cumulative hard admission accounting remain the operational bounds.

Eight further mutations are caught directly: restored T=0 value queries, a summed
first-action estimate, head-zero knowledge, merging exact zeros into positive bins,
an off-by-one quantile rank, an unscaled Maze6 estimate, an unscaled control cost and
changing the fixed temperature. Every mutation is restored before the gates. Shared
collection accepts the original pilot schema and requires the revised zero-query and
per-block disagreement schema for the new grid. Artifact tests check the actual draft,
its source/calibration hashes, all nine contrasts and the real shared-tooling batches.
The registered source and Cargo trees are unchanged by the pre-submission tests and
execution/analysis adapters. The exact approved musl file is copied into the dedicated
clean clone; no cluster rebuild is used.

The pre-submission row test independently counts non-identity transitions from each
evaluated block's start-goal pairs on every maze and all four arms. Substituting the
full knowledge universe in the runner makes this test fail. A negative row-schema test
rejects revised controls with nonzero priority queries, even if their match counter is
adjusted to hide them, or with non-null training variance. Removing that query guard
makes the negative test fail. Both mutations are restored before measurement.

`prepare_study.py` freezes the approved plan, pilot rows and operations. Each normal
`execute_batch.py` invocation derives twenty runs, includes all twenty-four roots in
the shared budget scope, and checks the grant and test-only schedule. Node-side
guards compare clean source, binary, hardware, preset, rows and pilot identities;
a real failure creates a shared STOP. No lease, host pinning, laptop automation or
additional monitor is used.
Shared submission and resumption also load the scope by its registered SHA-256 and
require the resolved batch root to belong to its resolved `batch_roots`, before any
budget query, directory creation or scheduler call. Plans without a shared scope keep
their existing execution path.

The first Maze4/K=2 array, 6109875, hit its registered process deadline at seed 44.
Thirteen runs completed; shared STOP interrupted six others. Its twenty allocations
used 5634 CPU-seconds. The separately approved `recovery.json` (SHA-256
`afae09a7e1e96ba48c35169cf7bd45ca6452c2a6dc303e2bb8db1d377e989615`)
permits only seeds 44/46/49/52/53/59/61 to retry with ten-minute limits in one
seven-job recovery array. Array 6109917 completed all seven, costing 2247 seconds.
The first STOP and all failed prefixes remain archived; all 49 repeated prefix
rows agree in binary64 bits. The combined twenty selected trajectories cost 5815
seconds; all twenty-seven attempts cost 7881. The whole remaining hard bound at
recovery admission, including the pilot, was 391875 seconds, below 110 hours.

`verify.py` checks every raw artifact and allocation, exact attempt scopes, immutable
operations and launch identities, and independently reproduces node-side pilot
checks. Analysis requires all 480 completed cells and all 180 pilot-overlapping rows.
It also requires exactly one admission event per declared cluster batch root, with no
foreign or duplicate root. The only additional submission is the approved recovery:
its resolution and submission receipt must match the second Maze4/K=2 ledger entry.
The seven interrupted prefixes are also compared with their complete retries.
`references.py` verifies the approved HER and pair-baseline archives without rerunning
them. `analyze.py` exports both test-success views, all nine paired comparisons,
exact rational thresholds, block curves, per-head diagnostics, distributions and
separate process/allocation/wall costs. Seeds remain the statistical units. Evaluation
quantiles are summarized across seeds; pooled histograms instead weight raw counts.
An unmeasured control training variance stays absent.
The exported integer head-success counts and exact checkpoint fractions support an
independent rational reconstruction in `validate_tables.py`: seed scores, both sets of
paired intervals, exact threshold crossings and allocation scope are checked without
calling the analysis arithmetic. Synthetic export mutations using unpaired intervals,
strict threshold crossing or charging historical references are all rejected.

Complete episodes retain the registered overshoot below cap: nominally equal budgets
can have slightly different actual_steps. Actual interactions are counted once and
updates equal three times that actual count; K never multiplies the budget.

Implemented-contract gates pass 309 Rust tests; Python suites pass 47/7/20/40/37/14/13/41
for tools, random policy, baseline pilot, grid, HER variants, maze baselines, composition
and value consistency. P9 columns 1--7 are unchanged. Cleaning all six workspace packages
before Clippy reproduces the same 22 older warnings, with none in the additions.

### Held-pair success with fixed-temperature consistency selection

The approved four-arm grid is complete: **480 selected runs, 487 attempts and 3920
selected checkpoint rows**, with training, validation and test blocks in each row.
All 180 overlapping seed-42 validation rows reproduce the pilot, subject only to the
documented control-counter changes and additive diagnostics; Maze6 T=24 has no pilot
oracle. All 49 interrupted-prefix rows reproduce their approved retries. No tuning or
additional experimental arm was run. The analysis and independent table reconstruction
use `6f9a9c3691dd96dd2fb4faf6d480697b989f929e`; the measurement source remains
`82c08b5a89a63878fddfb76be8d5e25d0ae17a41`, with an empty source/Cargo diff.

In the tables, V2/V4 mean `acs2vcp_k2`/`acs2vcp_k4` at T=24, and U2/U4 mean their
`_uniform` controls at T=0. HER is `acs2her`; ER-E is `acs2er_episodic`.
The approved historical HER and pair-baseline runs supply all four reference arms;
their costs are not charged to this execution. Every cell uses seeds 42--61 (n=20).
Success is the head mean within a seed. The primary view weights registered points
equally within each seed, then reports the seed mean and SE; the other view uses the
last point. These are proportions, not percentages or an area under the curve.
The horizon is 2M interactions, except Woods14 at 4M. Nominal points retain the
registered complete-episode overshoot; actual interactions are counted once.

| Maze | Arm | Checkpoint mean ± SE | Final point ± SE |
| --- | --- | --- | --- |
| Maze4 | V2 | 0.166319 ± 0.002271 | 0.211420 ± 0.006386 |
| Maze4 | V4 | 0.145747 ± 0.003231 | 0.193750 ± 0.005247 |
| Maze4 | U2 | 0.181964 ± 0.003941 | 0.224228 ± 0.005697 |
| Maze4 | U4 | 0.168113 ± 0.002532 | 0.234568 ± 0.004310 |
| Maze4 | HER | 0.184722 ± 0.004090 | 0.225000 ± 0.009620 |
| Maze4 | ER-E | 0.172608 ± 0.004452 | 0.227778 ± 0.008220 |
| Maze4 | ACS2 | 0.193403 ± 0.003761 | 0.325309 ± 0.009405 |
| Maze4 | ACS2ER | 0.166512 ± 0.004987 | 0.227160 ± 0.011862 |
| Maze5 | V2 | 0.122579 ± 0.002429 | 0.165203 ± 0.005105 |
| Maze5 | V4 | 0.103836 ± 0.001879 | 0.146171 ± 0.002908 |
| Maze5 | U2 | 0.130152 ± 0.001622 | 0.183671 ± 0.003574 |
| Maze5 | U4 | 0.124859 ± 0.001616 | 0.184516 ± 0.003482 |
| Maze5 | HER | 0.140541 ± 0.002868 | 0.191892 ± 0.006951 |
| Maze5 | ER-E | 0.111008 ± 0.003451 | 0.145721 ± 0.006571 |
| Maze5 | ACS2 | 0.131306 ± 0.002771 | 0.235586 ± 0.008371 |
| Maze5 | ACS2ER | 0.116104 ± 0.003337 | 0.160360 ± 0.009625 |
| Maze6 | V2 | 0.134516 ± 0.002544 | 0.198761 ± 0.004942 |
| Maze6 | V4 | 0.117244 ± 0.001747 | 0.177421 ± 0.004237 |
| Maze6 | U2 | 0.146664 ± 0.002226 | 0.205856 ± 0.004337 |
| Maze6 | U4 | 0.138725 ± 0.001911 | 0.223649 ± 0.003897 |
| Maze6 | HER | 0.156503 ± 0.002389 | 0.209234 ± 0.004852 |
| Maze6 | ER-E | 0.133615 ± 0.003676 | 0.181081 ± 0.011403 |
| Maze6 | ACS2 | 0.156954 ± 0.003462 | 0.284910 ± 0.010457 |
| Maze6 | ACS2ER | 0.128801 ± 0.003729 | 0.166441 ± 0.010022 |
| Maze7 | V2 | 0.126591 ± 0.001814 | 0.175579 ± 0.003451 |
| Maze7 | V4 | 0.116884 ± 0.001368 | 0.178646 ± 0.002054 |
| Maze7 | U2 | 0.140177 ± 0.001742 | 0.197454 ± 0.003434 |
| Maze7 | U4 | 0.128610 ± 0.002223 | 0.201678 ± 0.002658 |
| Maze7 | HER | 0.157523 ± 0.003102 | 0.207639 ± 0.005377 |
| Maze7 | ER-E | 0.138021 ± 0.003490 | 0.201157 ± 0.011896 |
| Maze7 | ACS2 | 0.147656 ± 0.003611 | 0.266435 ± 0.011896 |
| Maze7 | ACS2ER | 0.137124 ± 0.003336 | 0.179861 ± 0.010283 |
| Woods14 | V2 | 0.154971 ± 0.002798 | 0.180702 ± 0.006313 |
| Woods14 | V4 | 0.142325 ± 0.003824 | 0.169079 ± 0.005125 |
| Woods14 | U2 | 0.150195 ± 0.003606 | 0.171053 ± 0.005815 |
| Woods14 | U4 | 0.150146 ± 0.003098 | 0.171272 ± 0.003607 |
| Woods14 | HER | 0.164912 ± 0.005264 | 0.183333 ± 0.008197 |
| Woods14 | ER-E | 0.166862 ± 0.005303 | 0.200000 ± 0.018063 |
| Woods14 | ACS2 | 0.184795 ± 0.006324 | 0.197368 ± 0.014336 |
| Woods14 | ACS2ER | 0.172904 ± 0.008103 | 0.183333 ± 0.016471 |
| MazeMA | V2 | 0.172431 ± 0.004844 | 0.203889 ± 0.008112 |
| MazeMA | V4 | 0.178090 ± 0.003504 | 0.233611 ± 0.005735 |
| MazeMA | U2 | 0.188125 ± 0.006367 | 0.223333 ± 0.010660 |
| MazeMA | U4 | 0.183507 ± 0.004801 | 0.238889 ± 0.006474 |
| MazeMA | HER | 0.199028 ± 0.008341 | 0.213333 ± 0.013527 |
| MazeMA | ER-E | 0.197361 ± 0.007135 | 0.234444 ± 0.014552 |
| MazeMA | ACS2 | 0.187361 ± 0.006450 | 0.272222 ± 0.017725 |
| MazeMA | ACS2ER | 0.190972 ± 0.007079 | 0.214444 ± 0.018116 |

Every registered contrast follows, as mean paired difference ± SE and marginal 95%
t(19) interval (critical value 2.093024054408263). Heads are not extra statistical
replicates. There is no multiplicity correction or pooled test across mazes.

| Maze | Contrast | Checkpoint Δ ± SE [95% CI] | Final Δ ± SE [95% CI] |
| --- | --- | --- | --- |
| Maze4 | V2 − U2 | -0.015644 ± 0.003755 [-0.023503, -0.007785] | -0.012809 ± 0.007050 [-0.027564, +0.001947] |
| Maze4 | V4 − U4 | -0.022367 ± 0.003744 [-0.030203, -0.014530] | -0.040818 ± 0.005642 [-0.052626, -0.029009] |
| Maze4 | V2 − HER | -0.018403 ± 0.004229 [-0.027254, -0.009552] | -0.013580 ± 0.010772 [-0.036126, +0.008966] |
| Maze4 | V4 − HER | -0.038976 ± 0.004553 [-0.048506, -0.029445] | -0.031250 ± 0.011765 [-0.055875, -0.006625] |
| Maze4 | U2 − HER | -0.002758 ± 0.005657 [-0.014598, +0.009081] | -0.000772 ± 0.010404 [-0.022547, +0.021004] |
| Maze4 | U4 − HER | -0.016609 ± 0.004666 [-0.026375, -0.006842] | +0.009568 ± 0.010410 [-0.012220, +0.031356] |
| Maze4 | V2 − ER-E | -0.006289 ± 0.004758 [-0.016247, +0.003670] | -0.016358 ± 0.010146 [-0.037593, +0.004877] |
| Maze4 | V4 − ER-E | -0.026861 ± 0.005582 [-0.038544, -0.015179] | -0.034028 ± 0.010043 [-0.055047, -0.013008] |
| Maze4 | V4 − V2 | -0.020573 ± 0.003582 [-0.028071, -0.013075] | -0.017670 ± 0.009029 [-0.036567, +0.001227] |
| Maze5 | V2 − U2 | -0.007573 ± 0.003058 [-0.013974, -0.001172] | -0.018468 ± 0.006150 [-0.031340, -0.005597] |
| Maze5 | V4 − U4 | -0.021023 ± 0.001767 [-0.024722, -0.017325] | -0.038345 ± 0.004084 [-0.046893, -0.029796] |
| Maze5 | V2 − HER | -0.017962 ± 0.003746 [-0.025803, -0.010121] | -0.026689 ± 0.007470 [-0.042325, -0.011054] |
| Maze5 | V4 − HER | -0.036705 ± 0.002702 [-0.042360, -0.031049] | -0.045721 ± 0.005974 [-0.058225, -0.033217] |
| Maze5 | U2 − HER | -0.010389 ± 0.003790 [-0.018320, -0.002457] | -0.008221 ± 0.008636 [-0.026295, +0.009854] |
| Maze5 | U4 − HER | -0.015681 ± 0.003358 [-0.022710, -0.008653] | -0.007376 ± 0.006864 [-0.021743, +0.006991] |
| Maze5 | V2 − ER-E | +0.011571 ± 0.004553 [+0.002042, +0.021100] | +0.019482 ± 0.009637 [-0.000688, +0.039652] |
| Maze5 | V4 − ER-E | -0.007172 ± 0.004416 [-0.016416, +0.002072] | +0.000450 ± 0.008261 [-0.016841, +0.017742] |
| Maze5 | V4 − V2 | -0.018743 ± 0.002718 [-0.024432, -0.013054] | -0.019032 ± 0.005466 [-0.030473, -0.007590] |
| Maze6 | V2 − U2 | -0.012148 ± 0.003594 [-0.019670, -0.004627] | -0.007095 ± 0.007277 [-0.022325, +0.008136] |
| Maze6 | V4 − U4 | -0.021481 ± 0.002244 [-0.026178, -0.016784] | -0.046227 ± 0.006104 [-0.059004, -0.033451] |
| Maze6 | V2 − HER | -0.021988 ± 0.003529 [-0.029375, -0.014601] | -0.010473 ± 0.006095 [-0.023229, +0.002283] |
| Maze6 | V4 − HER | -0.039260 ± 0.002998 [-0.045534, -0.032985] | -0.031813 ± 0.007032 [-0.046531, -0.017095] |
| Maze6 | U2 − HER | -0.009840 ± 0.003435 [-0.017029, -0.002650] | -0.003378 ± 0.005913 [-0.015754, +0.008997] |
| Maze6 | U4 − HER | -0.017779 ± 0.003164 [-0.024401, -0.011156] | +0.014414 ± 0.005959 [+0.001942, +0.026887] |
| Maze6 | V2 − ER-E | +0.000901 ± 0.003472 [-0.006366, +0.008168] | +0.017680 ± 0.009849 [-0.002934, +0.038294] |
| Maze6 | V4 − ER-E | -0.016371 ± 0.003869 [-0.024469, -0.008273] | -0.003660 ± 0.012584 [-0.029998, +0.022678] |
| Maze6 | V4 − V2 | -0.017272 ± 0.002833 [-0.023202, -0.011342] | -0.021340 ± 0.006667 [-0.035295, -0.007385] |
| Maze7 | V2 − U2 | -0.013585 ± 0.002381 [-0.018568, -0.008602] | -0.021875 ± 0.004895 [-0.032119, -0.011631] |
| Maze7 | V4 − U4 | -0.011726 ± 0.002194 [-0.016319, -0.007133] | -0.023032 ± 0.003593 [-0.030552, -0.015512] |
| Maze7 | V2 − HER | -0.030932 ± 0.003300 [-0.037839, -0.024025] | -0.032060 ± 0.007424 [-0.047599, -0.016522] |
| Maze7 | V4 − HER | -0.040639 ± 0.002557 [-0.045992, -0.035287] | -0.028993 ± 0.005235 [-0.039949, -0.018037] |
| Maze7 | U2 − HER | -0.017347 ± 0.003342 [-0.024341, -0.010352] | -0.010185 ± 0.007403 [-0.025680, +0.005310] |
| Maze7 | U4 − HER | -0.028913 ± 0.003659 [-0.036572, -0.021255] | -0.005961 ± 0.006560 [-0.019690, +0.007769] |
| Maze7 | V2 − ER-E | -0.011429 ± 0.004148 [-0.020111, -0.002748] | -0.025579 ± 0.012540 [-0.051824, +0.000667] |
| Maze7 | V4 − ER-E | -0.021137 ± 0.003874 [-0.029245, -0.013029] | -0.022512 ± 0.011937 [-0.047496, +0.002473] |
| Maze7 | V4 − V2 | -0.009708 ± 0.001895 [-0.013675, -0.005741] | +0.003067 ± 0.003309 [-0.003859, +0.009994] |
| Woods14 | V2 − U2 | +0.004776 ± 0.004675 [-0.005009, +0.014560] | +0.009649 ± 0.009351 [-0.009922, +0.029220] |
| Woods14 | V4 − U4 | -0.007822 ± 0.004437 [-0.017108, +0.001465] | -0.002193 ± 0.006431 [-0.015653, +0.011267] |
| Woods14 | V2 − HER | -0.009942 ± 0.006468 [-0.023479, +0.003596] | -0.002632 ± 0.010517 [-0.024643, +0.019380] |
| Woods14 | V4 − HER | -0.022588 ± 0.006423 [-0.036031, -0.009144] | -0.014254 ± 0.009216 [-0.033543, +0.005035] |
| Woods14 | U2 − HER | -0.014717 ± 0.006019 [-0.027316, -0.002119] | -0.012281 ± 0.009275 [-0.031693, +0.007131] |
| Woods14 | U4 − HER | -0.014766 ± 0.005663 [-0.026619, -0.002913] | -0.012061 ± 0.010072 [-0.033141, +0.009019] |
| Woods14 | V2 − ER-E | -0.011891 ± 0.006610 [-0.025725, +0.001943] | -0.019298 ± 0.017973 [-0.056915, +0.018319] |
| Woods14 | V4 − ER-E | -0.024537 ± 0.007320 [-0.039857, -0.009217] | -0.030921 ± 0.019593 [-0.071929, +0.010087] |
| Woods14 | V4 − V2 | -0.012646 ± 0.003786 [-0.020570, -0.004723] | -0.011623 ± 0.006959 [-0.026188, +0.002942] |
| MazeMA | V2 − U2 | -0.015694 ± 0.006753 [-0.029828, -0.001561] | -0.019444 ± 0.012248 [-0.045080, +0.006191] |
| MazeMA | V4 − U4 | -0.005417 ± 0.006483 [-0.018985, +0.008151] | -0.005278 ± 0.007090 [-0.020118, +0.009562] |
| MazeMA | V2 − HER | -0.026597 ± 0.010033 [-0.047596, -0.005598] | -0.009444 ± 0.012624 [-0.035867, +0.016979] |
| MazeMA | V4 − HER | -0.020937 ± 0.010594 [-0.043112, +0.001237] | +0.020278 ± 0.015417 [-0.011991, +0.052547] |
| MazeMA | U2 − HER | -0.010903 ± 0.010470 [-0.032816, +0.011010] | +0.010000 ± 0.016538 [-0.024613, +0.044613] |
| MazeMA | U4 − HER | -0.015521 ± 0.009487 [-0.035378, +0.004336] | +0.025556 ± 0.014103 [-0.003962, +0.055074] |
| MazeMA | V2 − ER-E | -0.024931 ± 0.009289 [-0.044373, -0.005488] | -0.030556 ± 0.017750 [-0.067706, +0.006595] |
| MazeMA | V4 − ER-E | -0.019271 ± 0.006890 [-0.033692, -0.004850] | -0.000833 ± 0.016482 [-0.035330, +0.033663] |
| MazeMA | V4 − V2 | +0.005660 ± 0.005659 [-0.006184, +0.017503] | +0.029722 ± 0.010388 [+0.007980, +0.051464] |

For the primary VCP-minus-control comparison, intervals lie below zero on Maze4--7
and MazeMA at K=2, and on Maze4--7 at K=4. The remaining intervals include zero.
At the final point they lie below zero on Maze5/Maze7 at K=2 and Maze4--7 at K=4.
No VCP-minus-control interval lies wholly above zero in either view. This does not
imply that VCP loses every registered comparison: for example V2 minus episodic
replay on Maze5 is positive in the primary view. The inference is limited to this
fixed T, bound, hindsight configuration, pair protocol and interaction horizon.

### Exact threshold crossings at registered interaction points

Thresholds are the approved pair-baseline final mean test successes, represented
exactly as rational numbers. A crossing is the first registered nominal point whose
twenty-seed mean is greater than or equal to the threshold, with no interpolation.
It need not remain above the threshold at the final point. The historical baseline
crossing checks also pass. A dash means no crossing in the measured horizon.

| Maze | ACS2 final threshold | ACS2ER final threshold |
| --- | --- | --- |
| Maze4 | 527/1620 | 92/405 |
| Maze5 | 523/2220 | 89/555 |
| Maze6 | 253/888 | 739/4440 |
| Maze7 | 1151/4320 | 259/1440 |
| Woods14 | 15/76 | 11/60 |
| MazeMA | 49/180 | 193/900 |

| Maze | Arm | Steps to ACS2 threshold | Steps to ACS2ER threshold |
| --- | --- | --- | --- |
| Maze4 | V2 | — | — |
| Maze4 | V4 | — | — |
| Maze4 | U2 | — | 100000 |
| Maze4 | U4 | — | 100000 |
| Maze5 | V2 | — | 100000 |
| Maze5 | V4 | — | — |
| Maze5 | U2 | — | 100000 |
| Maze5 | U4 | — | 100000 |
| Maze6 | V2 | — | 100000 |
| Maze6 | V4 | — | 1000000 |
| Maze6 | U2 | — | 100000 |
| Maze6 | U4 | — | 100000 |
| Maze7 | V2 | — | — |
| Maze7 | V4 | — | — |
| Maze7 | U2 | — | 100000 |
| Maze7 | U4 | — | 300000 |
| Woods14 | V2 | — | — |
| Woods14 | V4 | — | — |
| Woods14 | U2 | — | — |
| Woods14 | U4 | — | — |
| MazeMA | V2 | — | 100000 |
| MazeMA | V4 | — | 100000 |
| MazeMA | U2 | — | 30000 |
| MazeMA | U4 | — | 100000 |

None of the four new arms crosses the ACS2 threshold. Woods14 crosses neither
threshold with any new arm. `thresholds.csv` also retains all four reused references.

### Common head disagreement and replay selection cost

These final-point cells are seed means ± SE. Knowledge uses the unchanged complete
goal-conditioned non-identity universe. Test disagreement instead uses the fixed
non-identity transitions from the test block's start-goal pairs. It is measured for
every multi-head arm with training counters paused and no state or stream change.
Total population counts every head; per-head populations and spread are retained in
`diagnostics.csv` and `point-diagnostics.csv` in both registered views.

| Maze | Arm | Knowledge ± SE | Test head variance ± SE | Exact-zero share ± SE | Total classifiers ± SE |
| --- | --- | --- | --- | --- | --- |
| Maze4 | V2 | 0.971586 ± 0.002363 | 12625.71 ± 894.80 | 0.007238 ± 0.000414 | 1900.35 ± 39.95 |
| Maze4 | V4 | 0.953251 ± 0.002238 | 21271.80 ± 998.53 | 0.006942 ± 0.000305 | 3750.00 ± 47.55 |
| Maze4 | U2 | 1.000000 ± 0.000000 | 38.76 ± 1.12 | 0.007459 ± 0.000273 | 2042.00 ± 29.47 |
| Maze4 | U4 | 0.999996 ± 0.000004 | 60.92 ± 1.14 | 0.007312 ± 0.000312 | 4040.00 ± 56.22 |
| Maze5 | V2 | 0.947776 ± 0.002815 | 24691.82 ± 1269.61 | 0.005326 ± 0.000279 | 2842.10 ± 42.19 |
| Maze5 | V4 | 0.914609 ± 0.003161 | 35712.78 ± 939.79 | 0.004868 ± 0.000274 | 5724.75 ± 54.73 |
| Maze5 | U2 | 0.999995 ± 0.000005 | 43.16 ± 1.49 | 0.005326 ± 0.000291 | 3130.10 ± 44.72 |
| Maze5 | U4 | 0.999946 ± 0.000015 | 71.70 ± 3.19 | 0.005269 ± 0.000226 | 6849.20 ± 65.23 |
| Maze6 | V2 | 0.946776 ± 0.002954 | 19713.55 ± 954.18 | 0.005746 ± 0.000276 | 3154.80 ± 41.61 |
| Maze6 | V4 | 0.912410 ± 0.002422 | 29899.99 ± 1058.35 | 0.004858 ± 0.000284 | 6331.95 ± 68.67 |
| Maze6 | U2 | 0.999995 ± 0.000005 | 49.01 ± 1.34 | 0.006102 ± 0.000276 | 3598.85 ± 50.21 |
| Maze6 | U4 | 0.999917 ± 0.000026 | 86.99 ± 3.80 | 0.004917 ± 0.000262 | 7466.95 ± 61.93 |
| Maze7 | V2 | 0.942476 ± 0.002049 | 30954.48 ± 1079.81 | 0.003388 ± 0.000327 | 3318.80 ± 48.24 |
| Maze7 | V4 | 0.903466 ± 0.002851 | 44786.13 ± 1331.56 | 0.003388 ± 0.000223 | 6658.60 ± 85.56 |
| Maze7 | U2 | 1.000000 ± 0.000000 | 47.51 ± 1.32 | 0.003738 ± 0.000313 | 3739.30 ± 43.86 |
| Maze7 | U4 | 0.999932 ± 0.000012 | 99.29 ± 15.54 | 0.003329 ± 0.000153 | 7994.60 ± 77.51 |
| Woods14 | V2 | 0.978318 ± 0.004325 | 13327.71 ± 1781.52 | 0.012255 ± 0.001996 | 606.25 ± 13.08 |
| Woods14 | V4 | 0.952045 ± 0.006817 | 19818.84 ± 985.45 | 0.003922 ± 0.001102 | 1324.30 ± 26.26 |
| Woods14 | U2 | 1.000000 ± 0.000000 | 87.52 ± 5.44 | 0.012255 ± 0.002119 | 605.25 ± 14.50 |
| Woods14 | U4 | 1.000000 ± 0.000000 | 125.17 ± 5.20 | 0.006863 ± 0.001757 | 1279.85 ± 20.81 |
| MazeMA | V2 | 0.969538 ± 0.005012 | 10349.70 ± 2055.32 | 0.001596 ± 0.000871 | 526.30 ± 11.36 |
| MazeMA | V4 | 0.960215 ± 0.004433 | 17178.88 ± 1598.10 | 0.000532 ± 0.000532 | 1168.45 ± 21.12 |
| MazeMA | U2 | 1.000000 ± 0.000000 | 64.37 ± 4.21 | 0.001596 ± 0.000871 | 545.95 ± 12.12 |
| MazeMA | U4 | 1.000000 ± 0.000000 | 100.75 ± 3.54 | 0.000000 ± 0.000000 | 1128.80 ± 24.19 |

The fixed-reference mean variance is much higher for prioritized arms than controls
on every maze, while final knowledge is lower. This is an association, not a causal
mediation test. Exact-zero shares and medians can be small even with a large upper
tail; per-seed p25/p50/p75/p90/p99 and maxima are averaged across seeds, rather than
called pooled quantiles. `distributions.csv` separately pools raw histogram counts,
including exact zeros and both the original equal-width bins and logarithmic bins,
for every point and all three blocks. Those distinguish the observed ranges that
the old first equal-width bin combined.

Training statistics below are cumulative through the final point, summarized per
seed. They describe the proposed and accepted sampling distributions, not the fixed
evaluation set. The bound B remains 250000 throughout. Uniform controls have exactly
one proposal per draw, acceptance one, zero priority value queries, no acceptance
coins and no measured training variance; missing variance is never replaced by zero.

| Maze | Arm | Proposal variance ± SE | Accepted variance ± SE | Acceptance ± SE | Proposals/draw ± SE |
| --- | --- | --- | --- | --- | --- |
| Maze4 | V2 | 8486.56 ± 465.60 | 52.33 ± 0.82 | 0.947496 ± 0.002370 | 1.055539 ± 0.002644 |
| Maze4 | V4 | 13528.71 ± 497.11 | 92.15 ± 1.10 | 0.903927 ± 0.002729 | 1.106476 ± 0.003334 |
| Maze5 | V2 | 14000.50 ± 566.63 | 70.37 ± 0.91 | 0.918494 ± 0.002608 | 1.088905 ± 0.003089 |
| Maze5 | V4 | 20753.24 ± 345.40 | 136.91 ± 1.54 | 0.853778 ± 0.001668 | 1.171350 ± 0.002280 |
| Maze6 | V2 | 14688.48 ± 421.14 | 81.07 ± 1.40 | 0.911803 ± 0.002213 | 1.096851 ± 0.002671 |
| Maze6 | V4 | 22548.43 ± 637.37 | 153.28 ± 3.03 | 0.840597 ± 0.003517 | 1.190027 ± 0.004993 |
| Maze7 | V2 | 16192.17 ± 624.72 | 82.61 ± 1.95 | 0.903858 ± 0.002940 | 1.106593 ± 0.003639 |
| Maze7 | V4 | 23212.43 ± 266.95 | 158.35 ± 3.49 | 0.833673 ± 0.001711 | 1.199607 ± 0.002464 |
| Woods14 | V2 | 8420.90 ± 512.55 | 67.19 ± 4.28 | 0.940607 ± 0.003197 | 1.063380 ± 0.003674 |
| Woods14 | V4 | 11366.45 ± 673.04 | 122.93 ± 4.06 | 0.898289 ± 0.005054 | 1.113922 ± 0.006499 |
| MazeMA | V2 | 5046.62 ± 404.46 | 55.96 ± 3.54 | 0.958698 ± 0.002957 | 1.043271 ± 0.003232 |
| MazeMA | V4 | 7353.04 ± 444.90 | 94.64 ± 3.77 | 0.933955 ± 0.003225 | 1.070960 ± 0.003734 |

Every run has three full replay steps per actual interaction and zero values-only
steps. The independent match identity remains `steps + 3*full + 2*values_only +
priority_value_queries`, so controls have exactly `10*steps` formations. Prioritized
arms add K queries per proposal. Objective scoring, selection and provenance calls,
accepted/proposal route composition, realized relabeled share, full/value-only counts
and classifier-perception tests are retained separately at every point. Selection
objective calls, failed draws and fallback counts are zero for these future-goal
arms. Prioritization is unweighted and changes the realized copy share; it does not
increase the number of applied learning steps.

### Completed allocations, population memory and elapsed time

All allocations use one CPU on `lem-cpu-normal`. These CPUTimeRAW totals include
every attempted grid run, including the seven initial incomplete attempts:

| Maze | V2, CPU-s | V4, CPU-s | U2, CPU-s | U4, CPU-s |
| --- | --- | --- | --- | --- |
| Maze4 | 7881 | 10420 | 3731 | 4109 |
| Maze5 | 9841 | 17198 | 5964 | 7179 |
| Maze6 | 11620 | 20515 | 6713 | 7866 |
| Maze7 | 11559 | 20726 | 7005 | 8241 |
| Woods14 | 2836 | 5279 | 1683 | 1984 |
| MazeMA | 1253 | 2259 | 880 | 1059 |

The grid used **177801 CPU-seconds**; all pilot attempts used **16041**. The total
is **193842 seconds = 53.845 CPU-hours**, within the approved 110, with no outstanding
reservations. Selected grid trajectories account for 175735 seconds and incomplete
attempts for 2066 seconds. The only recovery is the seven-seed exception described
above; all other registered twenty-job batches completed without retries.
The initial expected grid cost was 50.830212 hours; twice it plus the pilot was
106.116258 hours, versus a first-attempt hard bound including the pilot of 108.1225.
The approved recovery admission bound was 108.854167 hours. Forecasts and hard
reservations are not reported as actual usage.

A read-only completeness query on 2026-10-17 listed all allocations of alelys2099
since 2026-10-10 whose job names start with `tu-`, expanding array tasks. All 1655
returned allocations across 99 arrays map to exactly one archived ledger entry;
there are no unmapped allocations or unmapped CPU-seconds. The pair-baseline study
accounts for 24735 seconds including both pilots, the hindsight study for 124605
seconds (34.6125 hours), and this study for 193842 seconds (53.845 hours), comprising
16041 pilot and 177801 grid seconds. Twenty pilot tasks cancelled before allocation
are absent from the allocation-only query; their archived accounting records each
confirm CANCELLED, zero allocated CPUs and zero CPUTimeRAW. The batch-root admission
rule prevents new out-of-scope ledgers, the admission-log check audits the recorded
submission scope, and this independent allocation inventory checks its completeness.

The following are final-point or completed-process means ± SE for the twenty
selected runs per cell. Process CPU (user plus system), training wall time and
evaluation wall time are separate. The known agent/measurement memory lower bound
counts all heads and the shared store once; it excludes unfilled capacities and
allocator overhead. Peak RSS is a process measurement and includes other storage.
Transient accepted-batch peaks, per-head known bytes and population/store payloads
remain separate fields. Sampled training CPU in `run-costs.csv` is an estimate,
distinct from the completed-process CPU and allocation accounting.

| Maze | Arm | Process CPU s ± SE | Train wall s ± SE | Evaluation wall s ± SE | Known agent+measurement MiB ± SE | Peak RSS MiB ± SE |
| --- | --- | --- | --- | --- | --- | --- |
| Maze4 | V2 | 284.289 ± 8.635 | 288.471 ± 8.701 | 0.915 ± 0.021 | 1.090 ± 0.014 | 8.445 ± 0.069 |
| Maze4 | V4 | 510.489 ± 7.356 | 517.976 ± 7.481 | 1.820 ± 0.032 | 1.741 ± 0.017 | 8.693 ± 0.049 |
| Maze4 | U2 | 182.334 ± 5.101 | 184.320 ± 5.175 | 0.977 ± 0.018 | 1.140 ± 0.010 | 8.198 ± 0.014 |
| Maze4 | U4 | 201.315 ± 5.742 | 202.652 ± 5.819 | 1.992 ± 0.049 | 1.842 ± 0.020 | 8.979 ± 0.047 |
| Maze5 | V2 | 483.253 ± 8.007 | 487.848 ± 8.167 | 3.199 ± 0.054 | 1.378 ± 0.015 | 8.494 ± 0.009 |
| Maze5 | V4 | 844.421 ± 13.073 | 852.952 ± 13.543 | 6.303 ± 0.104 | 2.394 ± 0.019 | 10.130 ± 0.046 |
| Maze5 | U2 | 291.966 ± 11.124 | 293.172 ± 11.336 | 3.621 ± 0.087 | 1.479 ± 0.016 | 8.596 ± 0.025 |
| Maze5 | U4 | 349.213 ± 6.054 | 349.153 ± 6.187 | 8.265 ± 0.122 | 2.786 ± 0.023 | 11.177 ± 0.045 |
| Maze6 | V2 | 567.069 ± 11.025 | 575.536 ± 11.444 | 4.362 ± 0.081 | 1.475 ± 0.015 | 8.758 ± 0.035 |
| Maze6 | V4 | 1000.682 ± 12.734 | 1014.159 ± 13.615 | 8.608 ± 0.124 | 2.594 ± 0.024 | 10.982 ± 0.077 |
| Maze6 | U2 | 327.536 ± 7.877 | 329.546 ± 8.087 | 4.874 ± 0.082 | 1.630 ± 0.018 | 9.167 ± 0.045 |
| Maze6 | U4 | 384.448 ± 9.996 | 382.373 ± 10.275 | 9.930 ± 0.163 | 2.989 ± 0.022 | 12.000 ± 0.053 |
| Maze7 | V2 | 565.323 ± 9.796 | 572.623 ± 10.127 | 4.127 ± 0.082 | 1.533 ± 0.017 | 8.795 ± 0.045 |
| Maze7 | V4 | 1014.432 ± 18.391 | 1027.233 ± 19.498 | 8.185 ± 0.156 | 2.710 ± 0.030 | 11.103 ± 0.076 |
| Maze7 | U2 | 341.941 ± 7.799 | 344.394 ± 8.122 | 4.690 ± 0.085 | 1.679 ± 0.015 | 9.158 ± 0.050 |
| Maze7 | U4 | 402.205 ± 7.604 | 400.550 ± 7.807 | 10.124 ± 0.147 | 3.174 ± 0.027 | 12.262 ± 0.041 |
| Woods14 | V2 | 137.644 ± 3.743 | 140.095 ± 3.857 | 0.292 ± 0.007 | 0.555 ± 0.005 | 8.180 ± 0.008 |
| Woods14 | V4 | 254.590 ± 8.316 | 258.694 ± 8.694 | 0.616 ± 0.016 | 0.808 ± 0.009 | 8.178 ± 0.008 |
| Woods14 | U2 | 81.713 ± 2.043 | 82.914 ± 2.151 | 0.287 ± 0.007 | 0.554 ± 0.005 | 8.174 ± 0.007 |
| Woods14 | U4 | 95.997 ± 1.680 | 97.096 ± 1.754 | 0.618 ± 0.010 | 0.791 ± 0.007 | 8.175 ± 0.008 |
| MazeMA | V2 | 60.589 ± 1.245 | 61.623 ± 1.310 | 0.087 ± 0.002 | 0.560 ± 0.004 | 8.138 ± 0.012 |
| MazeMA | V4 | 109.701 ± 2.362 | 111.458 ± 2.456 | 0.191 ± 0.004 | 0.786 ± 0.007 | 8.129 ± 0.016 |
| MazeMA | U2 | 41.484 ± 1.085 | 42.333 ± 1.116 | 0.094 ± 0.002 | 0.566 ± 0.004 | 8.142 ± 0.013 |
| MazeMA | U4 | 50.692 ± 1.268 | 51.660 ± 1.301 | 0.199 ± 0.004 | 0.771 ± 0.008 | 8.132 ± 0.013 |

Raw data, binary, manifests, every allocation/attempt, failed prefixes, grant and
test-only receipts, approvals and frozen verifier are retained in two verified copies:
`~/tu_runs/7/approved-value-consistency-study/` on WCSS and the matching directory
beneath `~/Desktop/tu-runs/7/` locally. The raw manifest lists **6254 files and
530672932 bytes**, excluding itself; its SHA-256 is
`861b6bce501ac4422bf5e69c6b5f8ad97960bb1911ccba6b0ce7b1567f439948`.
Every listed hash and the inventory agree, and independent local and remote full
audits return the same verification result. Frozen verification operations are from
`6f9a9c3691dd96dd2fb4faf6d480697b989f929e`; node execution operations remain at
`f293a07680044a9b6cb116c8cc5656d7b156233e`.

Derived tables, figures, gate/mutation evidence and the Polish report are archived
under `~/tu_runs/7/value-consistency-results/` and the corresponding local results
directory beneath `~/Desktop/tu-runs/7/`. The analysis exports 96 primary summaries,
108 paired comparisons, 96 exact crossings, 7840 checkpoint fractions and 1920 seed
scores. `validate_tables.py` independently reconstructs their rational arithmetic and
cost scope from integer head-success counts. Static SVG/PNG files show test curves,
common disagreement, exact-zero shares and both sets of paired intervals; plotting
software is recorded separately and does not enter measurement. No convergence,
unregistered temperature optimum or superiority of all ensembles is claimed.

## Per-pair first decisions and capped maze values

The diagnostic study in `experiments/per-pair-diagnostics/` repeats five unchanged
presets on the six registered start-goal pair splits: ACS2, original-only episodic
ER, full HER, nontrivial HER and shortened HER, the latter three at p=2/3. The thirty
seed42 trajectories were a cost pilot under four allocated CPU-hours including
reservations. The subsequent exact registration and its fifteen-hour cumulative
limit were approved before seeds43--46 ran. No learning rule, agent setting or
checkpoint interface changes.

With `--per-start`, the existing per-pair record adds `first_decision`, containing
`random_fallback` and `winners`. Measurement adapters read their existing population
references after the actual first evaluation action. They scan matching classifiers
directly, without forming another instrumented match set, mutating a classifier or
calling a random source. No additional accessor in `acs2-agents` is needed. Without
the flag this scan and allocation are absent. Regression tests compare all deterministic
row fields in binary64 bits and final populations/random states with and without the
flag, for all five arms. Existing compact fixtures remain unchanged. Wall times and
source/hardware provenance use the established shared identity exclusions.

The acting selector maximizes `fitness * numerosity`, with fitness = q*r, over
matching change-anticipating classifiers. The action estimate instead maximizes
fitness within the chosen action set. The record preserves that distinction. Every
classifier for the chosen action tied at the global selection maximum contributes
its specified state and goal attribute counts, q, r, fitness, experience, numerosity
and selection score. The winner profile gives equal fractional credit to these
tied macroclassifiers, the conditional expectation under the existing uniform
shuffle. It does not claim to identify the hidden shuffled winner. Random fallbacks
have an empty winner list. This is a first-decision profile, not a population dump.

`acs2-measure/src/maze_truth.rs` and `acs2-maze-truth` use the public `MazeTopology`
transition and shortest-path interfaces in `acs2-envs`, with no edits to that crate.
Every action has its real successor, including self-loops on wall bumps. Immediate
goal arrival pays 1000; other actions have .95 times the shortest-path successor
value within cap-1. A shortest route of length d within the cap has value
1000*.95^(d-1), computed through explicit multiplications. Routes beyond the cap
have value zero. Every maximizing action is retained, including all eight when no
action can reach the goal in time. The Bellman maximum must equal the direct capped
shortest-path value bit for bit. Analysis also checks every recorded distance and
value before accepting a pair. The registered protocol does contain pairs beyond
the cap, so the uncapped exponential cannot hold on those pairs.

Primary analysis concatenates the three blocks with their existing pair weights
and normalizes the total, giving equal block mass. Goal-blind C takes a separate
weighted maximum over actions at each start. F, the empirical agent mode M and both
D rates exclude random fallbacks; D conditions on two goals at the same start with
disjoint optimal sets, using products of pair weights. Registered D contrasts use
the different-action rate; the both-optimal rate is also exported. Full-set C and
the random reference retain all pairs as requested. Eligible-set references and
distance views expose possible fallback selection and zero-value ties. Value errors
use one fixed full pair universe across arms. Winner shares expose solved/failed
and eligible/unconditional denominators. The registered winner profile uses all
first decisions, with zero credit for random fallbacks; its conditional share is
also exported. Undefined rates stay null with counts.

The shared grid collection path admits per-pair records only under an explicit
`per_start_diagnostics` manifest field for these five unchanged coordinate presets
and the complete three-block pair protocol. It validates exact pair membership,
weights, field sets, fallback consistency and winner scores. The additional identity
mode removes only per-pair `starts` before the existing canonical bitwise comparison;
all other deterministic fields, including newly encountered numeric fields, remain
checked. The pilot freezes historical references for all five seeds before new runs.
Execution reuses the shared one-shot dispatcher, immutable operations, node guards,
shared STOP, one accounting scope, grant checks and scheduler test-only admission.
The registered analysis fixes paired t(4) intervals, critical value
2.7764451051977987, without multiplicity correction. Curves, distance and failed-pair
breakdowns, block views and the plug-in binomial consistency histogram are post hoc.

The completed seed42 pilot uses measurement source
`6bd4aa7ecbec34fd30bead3576869e61788cb025`, musl binary SHA-256
`03c6a029da5808ea20c8835fa55bbdf7d85d5780b390001f41bc78f6c3aadd4b`,
and immutable operations `4c38c2817af882ce60738963c9aa30a1cbd1d61d`.
All thirty allocations completed on the first attempt. All 245 rows reproduce
the historical shared learning, evaluation and knowledge fields in binary64 bits;
208830 pair records pass the distance and capped-value checks. One thirty-job
array reserved four CPU-hours with twenty-way concurrency; actual `sacct`
CPUTimeRAW totals 3672 seconds (1.02 CPU-hours), with zero reservations. The
767-file raw inventory and both archive copies are independently verified. Six
model exports also reproduce byte for byte on aarch64 macOS and x86_64 musl.

The 180-record regression slice covers the first and last pair of every block,
all thirty runs at the first checkpoint, and every shared deterministic field.
Six additional archived distance rows cover all 5178 pairs. Repeated protocol
metadata is stored once per maze. Earlier fixtures retain their bytes. Seven
applied mutations are rejected: omitted successor discount, a moved wall bump,
dropped optimal ties, a global instead of per-start ceiling, an optimal-action
instead of agent-action mode, included random fallbacks, and a skipped numeric
identity field. The one-arm Maze4 local check uses 3000 interactions and ranks
nothing. Raw row files total 129525776 bytes; per-run sizes and individual row
ranges are exported outside Git with allocation, process and wall costs.

The final workspace also delegates the read-only profile through
`OneUpdateAdapter`, preserving its existing exact core-observer row comparison.
That adapter is outside the five registered arms; the frozen pilot binary and
its identity are retained. The final factory reproduces all thirty pilot slices.
Full workspace gates pass with 351 Rust tests (343 previously), and the new study
has 21 Python tests in addition to the 352 existing Python checks.

The single [registered diagnostic plan](../experiments/per-pair-diagnostics/plan.json),
SHA-256 `ec83bffbba7ca0d14315138abf03d6b485900d6f3c63dcfa0172ebe74a53d8d5`,
fixes 120 replications before seeds43--46 run. Expected total cost including the
pilot is 5.10 CPU-hours; doubled future cost plus pilot is 9.18; actual array hard
reservations plus pilot are 14.353333. The approved cumulative limit is fifteen
CPU-hours. Six twenty-job arrays use hard limits of 5, 8, 10, 10, 4 and 3 minutes
for Maze4, Maze5, Maze6, Maze7, Woods14 and MazeMA, respectively. Each limit is the
maximum across that maze's arms of ceil((2*pilot collector wall seconds+60)/60),
with a three-minute minimum. The completed replication and its measurements are
described below. The Polish reports and complete accounting remain outside the
checkout.

## Goal dependence and action value errors

The approved [per-pair registration](../experiments/per-pair-diagnostics/plan.json)
is complete: five unchanged arms, six mazes, seeds42--46, every original checkpoint
and all three evaluation blocks. The 120 replications and thirty pilot runs all
completed on their first allocation. Independent verification on WCSS and locally
accepts all 1225 shared rows in binary64 bits and 1044150 pair records, including
their distances, capped optima and weighted block aggregates. The two verification
objects and all 150 row-file hashes are identical. Source, musl binary and original
operations retain the pins given above. `sacct` CPUTimeRAW totals 19490 seconds:
3672 for the pilot and 15818 for the replications, or 5.413889 of the approved
fifteen allocated CPU-hours. No reservations remain.

Six twenty-job arrays were admitted sequentially, each after mechanical manifest
derivation, the shared grant check and `sbatch --test-only`. No learning run failed
or was repeated. Two controller calls ended before a fourth submission when the
original completed-row verifier exceeded the login memory limit. The resolved STOP
and diagnosis are retained. `dispatch_arrays.py` runs that unchanged verifier once
per complete array in bounded sequential foreground children and refuses retries
requiring cross-array prefix checks. The pinned operations files, node execution
and measurement binary were not modified. A later scheduler/accounting outage
delayed admission; no submission proceeded without those checks.

The registered inference uses five paired seed differences, sample standard errors
and marginal 95% t(4) intervals with critical value 2.7764451051977987, without
multiplicity correction. The primary weights give equal mass to each block. The
final point is two million environment interactions except Woods14 at four million.
The complete 228 entries, including every standard error and interval, are exported
in `registered-comparisons.csv` and JSON outside Git. Here E denotes episodic ER,
H full HER, N nontrivial HER and S shortened HER; all hindsight arms use p=2/3.

All ninety registered F-C intervals are below zero: every arm, every maze, at
30000, 100000 and the final point. C is the best structural goal-blind first-action
coverage for the fixed pair universe; this result alone does not show that a
policy ignores its goal. At the final point, H-E on F has intervals below zero on
Maze4, Maze5 and Maze7. S-E on F includes zero on every maze. S-H on F is positive
on Maze5; N-H on F is negative on Maze6 and Woods14. The other registered F
contrasts include zero except ACS2-E on Maze4, which is positive.

H-E on M is negative on Maze4--7, so HER's first action varies more across goals
there. H-E on D is positive on Maze4--6 and MazeMA; the intervals include zero
on Maze7 and Woods14. S-E on M is negative on Maze4--7 and MazeMA, while S-E on D
is positive on Maze4--7. ACS2-E has negative M on Maze4--5 and positive D on
Maze4--6. N-H has positive M on Maze5 and positive D on Maze7. Remaining registered
M and D contrasts include zero. Changing actions for incompatible goals and
choosing optimal actions are distinct properties.

The registered all-pair value contrasts use estimate minus Q* for the actual first
action, with optimal continuation within the remaining evaluation cap. Each cell
below gives mean difference (SE; [95% interval]), in reward units.

| Maze | H-E | N-H | S-H |
|---|---|---|---|
| Maze4 | 236.491 (16.713; [190.089, 282.894]) | 8.732 (13.672; [-29.227, 46.691]) | -21.194 (9.575; [-47.779, 5.392]) |
| Maze5 | 241.396 (5.727; [225.495, 257.297]) | 3.170 (1.071; [0.198, 6.142]) | -15.959 (0.569; [-17.538, -14.380]) |
| Maze6 | 264.174 (10.728; [234.387, 293.960]) | 10.619 (2.048; [4.932, 16.305]) | -16.785 (1.365; [-20.574, -12.995]) |
| Maze7 | 230.713 (3.827; [220.088, 241.337]) | 8.431 (1.458; [4.382, 12.479]) | -15.047 (2.505; [-22.004, -8.091]) |
| Woods14 | 354.809 (14.921; [313.382, 396.236]) | 20.417 (1.985; [14.904, 25.929]) | -51.640 (5.772; [-67.666, -35.615]) |
| MazeMA | 216.462 (18.805; [164.252, 268.672]) | 14.104 (3.145; [5.371, 22.837]) | -32.626 (5.727; [-48.525, -16.726]) |

H-E is positive on all six mazes. N-H is positive and S-H negative on five mazes;
both Maze4 intervals include zero. These are errors against an environment model,
not differences from the agent's realized return.

The registered winner profile is the fraction of all first decisions supported by
a winner specifying at least one goal attribute, with equal fractional credit for
tied macroclassifiers. Five-seed final means are:

| Maze | ACS2 | E | H | N | S |
|---|---:|---:|---:|---:|---:|
| Maze4 | .3403 | .2563 | .3948 | .4056 | .3764 |
| Maze5 | .3188 | .2038 | .3406 | .3053 | .3218 |
| Maze6 | .3063 | .2022 | .3498 | .3471 | .3261 |
| Maze7 | .3089 | .2559 | .3325 | .3379 | .3311 |
| Woods14 | .2795 | .1956 | .1895 | .1982 | .1839 |
| MazeMA | .2500 | .2033 | .2480 | .2456 | .2428 |

Their marginal intervals and standard errors are in the registered export. Most
winning mass has no specified goal attribute, but HER does not simply have less
goal-specific winning mass than E. This record does not identify which shared rule
received which hindsight updates.

All remaining views are post hoc. The nine figures (PNG and PDF) show F, M, D,
the winner profile, F_mod, F-F_mod, nonmodal mass, both-optimal D and the zero/one/two
goal-attribute split. Every curve is labelled post hoc and includes five-seed
means with marginal t(4) bands. Block, solved/failed and exact-distance exports
retain their denominators; the seed-consistency histogram is descriptive.

In the post-hoc modal decomposition, H's deviations from its own most frequent
action are useful on all six mazes: final F-F_mod intervals are positive. On
Maze4--7, H-E on F_mod is negative, whereas H-E on the modal gain is positive.
Thus the smaller HER F combines a poorer modal action with a larger useful gain
from deviations. This algebraic decomposition is not a causal attribution to a
learning mechanism. The modal action uses eligible pair weights at each start;
ties choose the lowest action index.

The post-hoc uniform ordered-pair sensitivity check preserves the positive H-E
value-error contrast on all six mazes. Twelve corresponding final interval
classifications change relative to registered weighting. In particular ACS2 and
E F-C on MazeMA then include zero, and the registered N-H D interval on Maze7
and N-H F interval on Woods14 also include zero, as does N-H value error on Maze5.
Full sensitivity tables retain
both weights; the registered results are not replaced. In the post-hoc winner
split, mean mass specifying both goal coordinates ranges from .0108 to .0574
across arm/maze cells. Final random fallbacks are zero; earlier seed/block cells
reach .1053, so their exclusion remains necessary.

These finite-budget diagnostics do not establish convergence or prove that
anticipation-based generalization causes inflated values. Greedy tie shuffling
can also contribute to action differences across goal evaluations. Q* uses optimal
continuation rather than the evaluated policy, and two Maze4 pairs have zero
capped value with all eight actions tied. Winner specificity is an equally weighted
profile over tied macroclassifiers, not the hidden shuffled identity. The five-seed
plug-in Binomial(5,k/5) comparison fits its rate to the same outcomes and supplies
no independent heterogeneity test.

Analysis source is frozen at `cc75661e828d8ba2fe6b061f3d7ed16953ead6d2`.
`analyze.py` streams one checkpoint row at a time; `validate_exports.py` independently
recomputes all 228 registered entries, 330 uniform and 180 modal contrasts, and
29290 curve intervals from 5050 seed cells. Eight applied mutations cover action
Q* attachment, full-set ceiling/random denominators, sample SE, t(4), all three
registered points, three-block pooling and equal winner scores; all fail tests.
Full gates pass: 351 Rust tests, 395 Python tests (43 in this study), identical P9
learning columns, and 22 pre-existing clippy warnings with none new after cleaning
all six workspace packages. Raw archives, inventories, tables, figures, accounting,
mutation logs and the Polish report have two verified copies under
`~/Desktop/tu-runs/per-pair-diagnostics/` and `~/tu_runs/per-pair-diagnostics/` on WCSS.

## Held-pair success with goal-specific copy rewards

The approved [goal-rule copy registration](../experiments/goal-rule-copies/plan.json),
SHA-256 `cb38ee22abc0a73c2411adc0a2e3ba921c36b45290353359bbe9ea95d6e57449`,
is complete. G denotes `acs2her_shortened_goal_rules`, S the archived shortened HER,
and E the archived episodic ER. G retains shortened HER at p=2/3 and changes only
reward updates on actual relabeled draws: after ALP, r and ir are updated only for
action-set rules specifying at least one goal attribute. Original draws, including
fallback, update every action-set rule. The bootstrap still uses the maximum
change-anticipating fitness over the whole next match set, including goal-blind
rules. ALP, GA, q, action choice and step order retain their original paths; the
thesis preset has GA disabled. Every interaction still receives three full-model
replay draws. Reward-update dose is deliberately different and is measured below.

The 114 new runs, seeds43--61, and the six unchanged seed42 pilot runs all completed
on their first allocation. All 980 rows and 208830 new-arm pair records pass source,
protocol, counter, aggregate and capped-value checks. Pair records cover seeds42--46;
seeds47--61 are compact. The two original references are reused without learning
allocations: 240 historical success trajectories and sixty per-pair trajectories.
The measurement commit remains `1c36582`; its musl SHA-256 remains
`880b0a89a661d42ce11ff1bd174674fb5c4ad626d97de27082f83ef2b454bc86`.
The test-only review closure is `b83222b`; frozen continuation operations are
`a756045`. The immutable pilot files and measurement binary were not rebuilt.

Allocation accounting deduplicated by JobIDRaw totals 18966 CPU-seconds, or
5.268333 CPU-hours including the 865-second pilot, within fifteen approved hours.
No allocation failed and no reservations remain. One 24-job diagnostic array and
three 30-job compact arrays used the shared manifest derivation, expanded queue,
grant and scheduler test-only checks. At most two streams each allowed twenty concurrent
jobs. The original pilot inventory remains protected; all later admissions
and common accounting are under `continuation/` in the external study archive.

Success uses only the held-pair test block. The primary measure is the equal-weight
mean of registered checkpoint successes within each seed; the final point is two
million interactions except Woods14 at four million. Comparisons pair seeds42--61,
using marginal 95% t(19) intervals without multiplicity correction. Each cell below
is a mean difference followed by its interval, in success fractions.

| Maze | Primary G-S | Primary G-E | Final G-S | Final G-E |
|---|---|---|---|---|
| Maze4 | +0.080826 [+0.065621, +0.096031] | +0.114198 [+0.099172, +0.129223] | +0.108642 [+0.080989, +0.136295] | +0.118519 [+0.091865, +0.145172] |
| Maze5 | +0.038654 [+0.026468, +0.050841] | +0.087134 [+0.076437, +0.097831] | +0.044369 [+0.020752, +0.067987] | +0.104279 [+0.085532, +0.123027] |
| Maze6 | +0.049718 [+0.036353, +0.063084] | +0.102337 [+0.092553, +0.112120] | +0.056081 [+0.030825, +0.081337] | +0.120270 [+0.095176, +0.145365] |
| Maze7 | +0.057089 [+0.047632, +0.066546] | +0.091551 [+0.078014, +0.105087] | +0.068519 [+0.051756, +0.085281] | +0.094213 [+0.064544, +0.123882] |
| Woods14 | -0.018519 [-0.040056, +0.003019] | +0.048051 [+0.034370, +0.061731] | -0.014912 [-0.058707, +0.028883] | +0.042982 [-0.000258, +0.086223] |
| MazeMA | +0.038889 [+0.014729, +0.063049] | +0.065139 [+0.038915, +0.091363] | +0.057778 [+0.013473, +0.102083] | +0.071111 [+0.031818, +0.110404] |

The registered outcome is **helps**. Relative to S, both primary and final intervals
are wholly positive on Maze4--7 and MazeMA; neither has a wholly negative interval.
Woods14 has negative point estimates with intervals including zero, so the result
does not establish absence of a Woods14 cost. Relative to E, primary intervals are
positive on all six mazes; final intervals are positive on five, with Woods14
including zero. The registered trade-off predicate is checked before helps and is
false here.

The mechanism test uses five paired seeds42--46 at the final point, pooling all
three blocks with their original weights and equal block mass. Its intervals are
marginal 95% t(4), without multiplicity correction. F is first-action optimality
among nonfallback decisions; F_mod is the optimality of the agent's own weighted
modal action at each start, with the lowest action index breaking modal ties.
The overestimate share also excludes fallbacks and uses strict estimate > V*.
Estimate-minus-Q* and within-start slope retain all pairs, including fallbacks.

| Maze | G-S F_mod | G-S share estimate > V* |
|---|---|---|
| Maze4 | +0.161082 [+0.063193, +0.258970] | -0.146384 [-0.171474, -0.121295] |
| Maze5 | +0.086712 [+0.011199, +0.162225] | -0.092868 [-0.136726, -0.049010] |
| Maze6 | +0.065465 [+0.001348, +0.129583] | -0.093844 [-0.139374, -0.048313] |
| Maze7 | +0.135467 [-0.025722, +0.296656] | -0.054227 [-0.066335, -0.042120] |
| Woods14 | -0.052924 [-0.122256, +0.016408] | -0.209357 [-0.296306, -0.122408] |
| MazeMA | +0.040926 [-0.044428, +0.126280] | -0.187963 [-0.242564, -0.133362] |

The registered mechanism criterion is met on Maze4, Maze5 and Maze6: G-S F_mod is
positive and G-S overestimate share is negative on the same three mazes. Maze7's
F_mod interval includes zero. G-S F is positive on Maze4--7 and includes zero on
Woods14 and MazeMA. G-E F is positive only on Maze5; every G-E F_mod interval
includes zero. These five-seed first-decision tests are distinct from the
registered twenty-seed whole-episode success comparisons.

G-S estimate-minus-Q* and overestimate-share intervals are below zero on all six
mazes. The corresponding G-E intervals are above zero on every maze: removing
blind-rule copy rewards reduces the hindsight excess, while G still has more
overestimation than E. Within-start slope contrasts are positive
against both references on Maze4--7 and Woods14, and include zero on MazeMA.
Q* is the capped optimal continuation value for the actual chosen first action,
not the agent's realized return. The full 84 registered contrasts and every seed
difference are exported in CSV and JSON outside Git.

All remaining summaries are post hoc. Final cumulative value-dose counters,
averaged equally over twenty seeds, give these fractions:

| Maze | Copies with a goal-specific rule in the action set | Skipped share of all reward-update opportunities | Retained share of blind-rule opportunities |
|---|---:|---:|---:|
| Maze4 | 0.5036 | 0.3636 | 0.4692 |
| Maze5 | 0.4626 | 0.3681 | 0.4694 |
| Maze6 | 0.4678 | 0.3794 | 0.4524 |
| Maze7 | 0.4883 | 0.3652 | 0.4580 |
| Woods14 | 0.3037 | 0.3504 | 0.5774 |
| MazeMA | 0.3371 | 0.3725 | 0.5484 |

Opportunities count post-ALP macroclassifiers, not numerosity. The retained-blind
fraction is original blind updates divided by original blind updates plus skipped
relabeled blind opportunities in the observed trajectory. It is not a reconstructed
value-update count for S or E, whose historical rule-level counters are unavailable.
The intervention holds full-model draw volume fixed while reducing reward-update
volume; these results cannot be described as matched value-update-dose comparisons.

The planned F and F_mod curves use the pooled view, five-seed means and marginal
t(4) bands. All fourteen PNG/SVG exports are labelled post hoc: six two-panel maze
figures and a six-maze overview. Additional post-hoc exports retain the uniform-pair
view, per-block views, within-start spread, F-C=(F_mod-C)+(F-F_mod), and the
component of D whose action changes require a cross-action tie. None replaces a
registered success or mechanism contrast. These finite-budget results establish
the registered intervention effect, not convergence or a complete explanation of
value aliasing. The capped-value and tied-winner limitations of the earlier per-pair
study still apply.

Raw data, accounting, protected pilot inventory, verification, complete tables,
figures and the Polish executor report are under `~/Desktop/tu-runs/goal-rule-copies/`
and `~/tu_runs/goal-rule-copies/` on WCSS. Reproduction commands and authorization
checks are in [the study README](../experiments/goal-rule-copies/README.md).

## Reward recipient choice at a calibrated skip dose

The approved [reward-dose registration](../experiments/reward-update-dose-control/plan.json),
SHA-256 `10aafe270bd05de0822efe5dd467b8a6b35228e33ad4755c1b056f36b5fe9d53`,
is complete within its fourteen cumulative CPU-hour limit. R denotes
`acs2her_shortened_random_rules`, G the archived goal-rule copies, and S the archived
shortened HER. R retains p=2/3 and three full-model draws per interaction. On actual
relabeled draws, each post-ALP action-set macroclassifier independently skips r and ir
updates with the registered maze-specific probability, ignoring goal attributes.
Original draws, including fallback, update every rule and consume no skip coin.
The injected seed-derived skip stream participates in read-only evaluation snapshots.
ALP, GA, q, learning order, policy construction and the whole-next-match-set bootstrap
retain their original algorithms; the thesis preset has GA disabled.

The six probabilities are the required pooled integer ratios from G's final
seeds42--61 counters. The [execution record](../experiments/reward-update-dose-control/README.md)
and [approval](../experiments/reward-update-dose-control/approval.json) preserve the
measurement commit `cebf171` and musl SHA-256
`734021b127f9b801ea6ef1209770c17d8089d59b5c7ec9dc7b73e5e251a33be6`.
Review closure `dd2ced2` changes only two tests, detecting extra original/fallback
coins and the two independent dose-limit mutations. Frozen continuation operations
are `3f41409`; the measurement binary was not rebuilt.

All 114 new seed43--61 runs completed on their first allocation. The unchanged six
seed42 pilot runs give 120 R trajectories, 980 rows and 208830 per-pair records on
seeds42--46. Source, protocol, cumulative counters, pair aggregates and capped-value
checks pass. G, S and E are reused from their original archives: 360 success
trajectories and ninety per-pair trajectories, with no new reference learning.
Allocated CPU accounting, deduplicated by JobIDRaw over every attempt, totals 17448
seconds (4.846667 CPU-hours), including the 827-second pilot. All allocations completed;
zero reservations and failed attempts remain. One 24-job diagnostic array and three
30-job compact arrays used mechanical derivation, fresh grant and expanded queue
checks, scheduler test-only, node guards and a shared STOP, with at most two streams
and forty running jobs.

Success uses the held-pair test block, paired over seeds42--61. The primary measure
is the equal-weight mean of registered checkpoints within each seed; the final point
is two million interactions, four million on Woods14, with complete-episode overshoot.
Each cell is a mean paired difference followed by its marginal 95% t(19) interval,
in success fractions, without multiplicity correction.

| Maze | Primary G-R | Primary R-S | Final G-R | Final R-S |
|---|---|---|---|---|
| Maze4 | +0.059645 [+0.043569, +0.075721] | +0.021181 [+0.006963, +0.035398] | +0.031790 [+0.001313, +0.062267] | +0.076852 [+0.046343, +0.107361] |
| Maze5 | +0.037275 [+0.024539, +0.050011] | +0.001380 [-0.004611, +0.007370] | +0.016892 [-0.012598, +0.046382] | +0.027477 [+0.006530, +0.048425] |
| Maze6 | +0.031166 [+0.019945, +0.042386] | +0.018553 [+0.005296, +0.031810] | +0.008784 [-0.016240, +0.033807] | +0.047297 [+0.026277, +0.068318] |
| Maze7 | +0.043229 [+0.033744, +0.052714] | +0.013860 [+0.004634, +0.023086] | +0.027778 [+0.007091, +0.048465] | +0.040741 [+0.017568, +0.063914] |
| Woods14 | +0.003119 [-0.015527, +0.021765] | -0.021637 [-0.042701, -0.000574] | +0.007018 [-0.028464, +0.042499] | -0.021930 [-0.069125, +0.025266] |
| MazeMA | +0.030972 [+0.013061, +0.048883] | +0.007917 [-0.015252, +0.031085] | +0.022222 [-0.013328, +0.057773] | +0.035556 [-0.009891, +0.081002] |

The registered outcome is **rule choice beyond fewer updates**: A+=5, A-=0 and B+=3.
G-R primary intervals are positive on Maze4--7 and MazeMA. R-S primary intervals
are positive on Maze4, Maze6 and Maze7, include zero on Maze5 and MazeMA, and are
negative on Woods14. Woods14 is reported and excluded from the registered outcome.
G-R final intervals are positive on Maze4 and Maze7 and include zero on the other
four mazes. R-S final intervals are positive on Maze4--7 and include zero on
Woods14 and MazeMA. These finite horizons leave convergence open.

The mechanism test uses final-point seeds42--46, pooling all three blocks with
recorded pair weights and equal block mass. F and F_mod retain the preceding
per-pair definitions and exclude random fallbacks. Winner goal mass credits each
first decision to rules specifying a goal attribute: tied classifier winners split
credit equally and fallbacks contribute zero. Its denominator includes all first
decisions. Intervals below are paired marginal 95% t(4), without multiplicity
correction; these five-seed first-decision tests are separate from twenty-seed
whole-episode success.

| Maze | G-R F_mod | G-R winner goal mass | R-S F_mod | R-S winner goal mass |
|---|---|---|---|---|
| Maze4 | +0.021634 [-0.048947, +0.092216] | +0.187184 [+0.118347, +0.256022] | +0.139447 [+0.080517, +0.198378] | +0.010170 [-0.014548, +0.034889] |
| Maze5 | +0.061862 [+0.014103, +0.109621] | +0.217793 [+0.175778, +0.259807] | +0.024850 [-0.040977, +0.090677] | +0.001051 [-0.027335, +0.029437] |
| Maze6 | +0.033183 [-0.003087, +0.069454] | +0.185886 [+0.139260, +0.232512] | +0.032282 [-0.039554, +0.104118] | +0.020495 [-0.023893, +0.064884] |
| Maze7 | +0.082152 [-0.031823, +0.196128] | +0.185896 [+0.174220, +0.197573] | +0.053315 [-0.028773, +0.135402] | +0.039171 [+0.019241, +0.059100] |
| Woods14 | -0.021637 [-0.064140, +0.020865] | +0.147661 [+0.122085, +0.173237] | -0.031287 [-0.102531, +0.039958] | -0.004678 [-0.061671, +0.052314] |
| MazeMA | +0.067407 [-0.104659, +0.239474] | +0.096667 [+0.053583, +0.139750] | -0.026481 [-0.212489, +0.159526] | +0.052963 [-0.014963, +0.120889] |

The registered mechanism-separation criterion is **not met**. G-R winner goal mass
is positive on all six mazes, but G-R F_mod is positive only on Maze5. Their joint
condition therefore holds on one of Maze4--7, below the required three. G-R F is
positive only on Maze7; R-S F and F_mod are positive only on Maze4. R-S winner goal
mass is positive only on Maze7. All other intervals for these contrasts include zero.

G-R estimate-minus-Q* intervals are negative on Maze5--7 and include zero elsewhere;
R-S intervals are negative on all six mazes. G-R estimate-above-V* intervals include
zero on every maze; R-S intervals are negative on all six. Within-start slope
contrasts for both G-R and R-S are positive on Maze5--7 and Woods14 and include
zero on Maze4 and MazeMA. Q* is the capped value of the chosen first action;
V* is the capped optimum. Estimate-minus-Q* and slope retain fallbacks, while the
strict estimate > V* share excludes them. All 96 registered comparisons and their
seed differences are exported in CSV and JSON.

The registered final dose check averages each seed's cumulative opportunity shares
equally over twenty seeds. Pi retains its pooled G-count definition. Opportunities
count post-ALP macroclassifiers, without numerosity weighting. All-opportunity skips
combine both origins; original skips are zero in both arms.

| Maze | Pi | R relabeled skip share | R all skip share | G all skip share | R-G all difference |
|---|---:|---:|---:|---:|---:|
| Maze4 | 0.624451 | 0.624490 | 0.360133 | 0.363620 | -0.003488 |
| Maze5 | 0.632107 | 0.632152 | 0.368261 | 0.368104 | +0.000157 |
| Maze6 | 0.642513 | 0.642568 | 0.381836 | 0.379389 | +0.002447 |
| Maze7 | 0.619359 | 0.619395 | 0.364798 | 0.365208 | -0.000410 |
| Woods14 | 0.796416 | 0.796450 | 0.356823 | 0.350352 | +0.006471 |
| MazeMA | 0.788713 | 0.788773 | 0.371098 | 0.372485 | -0.001387 |

Every maze passes both registered tolerances. The largest absolute R-minus-pi
relabeled difference is 0.000059505 on MazeMA, below 0.01. The largest absolute
all-opportunity R-G difference is 0.006471438 on Woods14, below 0.02. No maze has
a registered dose limitation. Recipient selection has a positive primary contrast
against this calibrated random control on all five decision mazes. R also removes
some goal-blind copy rewards, so R-S combines recipient and count changes; its
positive intervals alone do not identify update count as the cause.

All remaining summaries are labelled post hoc. The fourteen PNG/SVG exports show
pooled F and F_mod over training for R, G and S, with five-seed means and marginal
t(4) bands. These curves and the supplementary block/uniform-pair views retain the
capped-value and tied-winner limitations of the original per-pair study. They do
not replace the registered contrasts or the unmet mechanism criterion.
Raw data, accounting, preserved pilot inventory, full tables, figures and the Polish
executor report are under `~/Desktop/tu-runs/reward-update-dose-control/` and
`~/tu_runs/reward-update-dose-control/` on WCSS, with two verified archive copies.

## Per-goal reward values with a shared transition model

The approved [per-goal reward registration](../experiments/per-goal-reward/plan.json),
SHA-256 `185e080e5df99cb933a65b76147463a19ea4ef6aa05fe646eb0e0b9be79f46a3`,
compares E+1 (`acs2er_episodic_per_goal_reward`) with archived episodic ER (E),
and S+1 (`acs2her_shortened_per_goal_reward`) with archived shortened HER at
p=2/3 (S). G is the archived goal-rule-copy arm. R is preserved as a reference
input and has no registered comparison in this study.

Each new run learns one classifier population shared by all its goals. The
agent-owned `PerGoalRewards` table in `acs2-agents/src/per_goal_reward/` aligns
dense classifier rows with a sorted finite goal set. Reinforcement updates use
the draw's goal; copies use the relabeled goal and original/fallback draws use
the original goal. The next-match maximum of q*r, training and greedy evaluation
scores q*r*num, and per-pair first-action estimates all use that goal's entry.
The shared scalar r/ir fields do not drive these paths. Transition learning,
q, marks, numerosity, subsumption and the three-draw model-update schedule retain
the base algorithms. Populations can differ across runs as their decisions differ.
This deliberately removes reward-value generalization across goals and departs
from Butz's ACS2 in the reinforcement part.

Creation follows the base constructor: covering starts each entry at r=0 and
ir=initial_ir, general classifiers at initial_r/initial_ir, and ALP offspring
inherit every parent value. New lifetime update flags are false. Deletion removes
the corresponding row; subsumption keeps the existing owner's values. Every row
records reward writes by origin, current classifier-goal pairs and live entries
updated in their own lifetime. Inheritance is not a reward write. The table, flags
and counters participate in read-only evaluation snapshots. GA and restore are
rejected. The one-goal case reproduces its base arm bit for bit. No shared core,
Configuration, replay sample or checkpoint codec changes are involved.

Measurement source remains `7a7ae7b`; the musl binary SHA-256 remains
`0d57d9aa63402b6b3d1d0919b570e43d423dc28dc5c6adad434fddbd10a03193`.
Review closure `dd86876` adds only the strict upper-zero-boundary test for both
success measures and all four contrasts. P7 (`ci_high <= 0`) fails all eight
subcases; the correct production condition `ci_high < 0` is unchanged.
Frozen execution operations are `a84c3ac`; verification and figure tools are
`8a4a314`. The measurement binary was not rebuilt and the pilot was not repeated.

The 228 new seed43--61 runs and twelve unchanged seed42 pilot runs completed
on their first allocations: 1960 rows and 417660 new-arm pair records.
Pair records cover seeds42--46; seeds47--61 are compact. The full pilot inventory,
frozen operations, source/hardware identities, registered assignments, counters,
pair aggregates and capped environment values pass verification. All 600 reference
index entries match 540 original archive files; references were not rerun.
JobIDRaw-deduplicated allocation accounting totals 33384 CPU-seconds
(9.273333 CPU-hours), including the 1648-second pilot and every attempt,
within the approved cumulative 29 CPU-hours. Zero failures and reservations remain.
Each of eight arrays was rederived before submission with fresh grant/queue checks,
scheduler test-only, pinned source/binary checks, node guards and shared STOP.
At most two streams and forty running jobs were authorized.

Success uses the held-pair test block, paired over seeds42--61. The primary
measure equally averages all registered checkpoints within each seed. Final points
are two million interactions, four million on Woods14, with complete-episode
overshoot. The interaction is (S+1-S)-(E+1-E) within each seed before its interval.
Cells below are mean differences and marginal 95% t(19) intervals in success
fractions, without multiplicity correction. Display rounding is six decimals;
all signs and decisions use the unrounded binary64 endpoints.

### Primary held-pair success

| Maze | S+1 - S | E+1 - E | interaction | S+1 - G |
|---|---|---|---|---|
| Maze4 | +0.545756 [+0.536761, +0.554751] | +0.500270 [+0.490102, +0.510439] | +0.045486 [+0.032666, +0.058307] | +0.464931 [+0.448072, +0.481789] |
| Maze5 | +0.484882 [+0.476063, +0.493700] | +0.480574 [+0.470961, +0.490188] | +0.004307 [-0.010615, +0.019229] | +0.446227 [+0.434604, +0.457851] |
| Maze6 | +0.465541 [+0.455779, +0.475302] | +0.473536 [+0.466491, +0.480581] | -0.007995 [-0.020493, +0.004502] | +0.415822 [+0.403536, +0.428108] |
| Maze7 | +0.433999 [+0.425408, +0.442589] | +0.446788 [+0.436940, +0.456636] | -0.012789 [-0.023927, -0.001652] | +0.376910 [+0.366711, +0.387108] |
| Woods14 | +0.449513 [+0.429350, +0.469676] | +0.514815 [+0.502500, +0.527129] | -0.065302 [-0.092243, -0.038361] | +0.468031 [+0.454355, +0.481707] |
| MazeMA | +0.317778 [+0.299381, +0.336175] | +0.348611 [+0.332597, +0.364625] | -0.030833 [-0.055260, -0.006406] | +0.278889 [+0.257747, +0.300031] |

### Final held-pair success

| Maze | S+1 - S | E+1 - E | interaction | S+1 - G |
|---|---|---|---|---|
| Maze4 | +0.759259 [+0.738300, +0.780218] | +0.770062 [+0.753272, +0.786852] | -0.010802 [-0.034844, +0.013239] | +0.650617 [+0.631399, +0.669836] |
| Maze5 | +0.794144 [+0.783392, +0.804896] | +0.854279 [+0.840527, +0.868032] | -0.060135 [-0.080794, -0.039476] | +0.749775 [+0.733727, +0.765822] |
| Maze6 | +0.754730 [+0.743214, +0.766246] | +0.818243 [+0.794301, +0.842185] | -0.063514 [-0.089853, -0.037174] | +0.698649 [+0.676784, +0.720514] |
| Maze7 | +0.773148 [+0.760053, +0.786243] | +0.798843 [+0.773944, +0.823741] | -0.025694 [-0.050434, -0.000955] | +0.704630 [+0.688513, +0.720746] |
| Woods14 | +0.742105 [+0.712429, +0.771781] | +0.800000 [+0.762195, +0.837805] | -0.057895 [-0.102796, -0.012994] | +0.757018 [+0.725354, +0.788681] |
| MazeMA | +0.366667 [+0.333692, +0.399642] | +0.438889 [+0.407802, +0.469976] | -0.072222 [-0.103492, -0.040953] | +0.308889 [+0.278727, +0.339051] |

### Registered success decisions

A+ counts ci_low > 0 and A- counts ci_high < 0 over all six mazes. An endpoint
touching zero counts neither. Primary and final decisions remain separate.

| Measure | Contrast | A+ | A- | Registered verdict |
|---|---|---:|---:|---|
| primary | S+1 - S | 6 | 0 | improves |
| primary | E+1 - E | 6 | 0 | improves |
| primary | interaction | 1 | 3 | mixed |
| primary | S+1 - G | 6 | 0 | improves |
| final | S+1 - S | 6 | 0 | improves |
| final | E+1 - E | 6 | 0 | improves |
| final | interaction | 0 | 5 | copies gain less from per-goal values |
| final | S+1 - G | 6 | 0 | improves |

### Final interaction and success levels — post hoc context

The registered final label "copies gain less from per-goal values" is retained.
The following success levels and direct new-arm contrasts are **post hoc**, from
section B and the JSON of the independent `POST-HOC-ETAP2` review, test block,
seeds42--61. They limit interpretation of that label.

| Maze | E+1 final | S+1 final | S+1 - E+1, marginal 95% t(19) |
|---|---:|---:|---|
| Maze4 | 0.997840 | 0.996914 | -0.000926 [-0.003274, +0.001422] |
| Maze5 | 1.000000 | 0.999775 | -0.000225 [-0.000697, +0.000246] |
| Maze6 | 0.999324 | 1.000000 | +0.000676 [-0.000097, +0.001448] |
| Maze7 | 1.000000 | 1.000000 | +0.000000 [+0.000000, +0.000000] |
| Woods14 | 1.000000 | 1.000000 | +0.000000 [+0.000000, +0.000000] |
| MazeMA | 0.673333 | 0.614444 | -0.058889 [-0.073703, -0.044075] |

At the final point on Maze7 and Woods14 both new arms solve every test pair in
every seed: success is exactly one, so the interaction equals -(S-E). Maze4--6
are near that bound, and the direct S+1-E+1 intervals include zero; these are not
equivalence tests. Under this ceiling the negative interaction supplies no
additional evidence of a generally weaker hindsight-copy mechanism. It largely
reflects the earlier S-E advantage and the limited room for improvement.
MazeMA is different: final E+1=0.673333 and S+1=0.614444, with direct difference
-0.058889 [-0.073703, -0.044075], away from the ceiling. Here the post-hoc contrast
also shows a final E+1 advantage within the registered finite budget. Neither
case establishes convergence or a universal ranking of the copy mechanism.

### Final first-decision mechanism

Mechanism contrasts use final-point seeds42--46, paired before marginal 95% t(4)
intervals. Pooling retains recorded pair weights and gives each of the training,
validation and test blocks equal mass despite unequal block sizes. F is the
weighted optimal chosen-action fraction. F_mod scores the within-start modal
action, with lowest-index modal tie breaking. Both exclude random fallbacks.
Within-start slope and spread include fallbacks, as does estimate-Q*. The
estimate>V* share excludes them and uses strict binary64 comparison. Slope is
weighted within-start covariance(estimate,Q*)/variance(Q*); spread is the weighted
within-start estimate standard deviation. Value differences and spreads use reward
units; shares and slopes are dimensionless. Undefined seed metrics invalidate an
interval; none are dropped or imputed.

| Maze | S+1 - S within_start_slope | S+1 - S F_mod | E+1 - E within_start_slope | E+1 - E F_mod |
|---|---|---|---|---|
| Maze4 | +0.518382 [+0.461719, +0.575045] | +0.313463 [+0.235108, +0.391817] | +0.500231 [+0.438674, +0.561788] | +0.206290 [+0.124413, +0.288168] |
| Maze5 | +0.919817 [+0.909794, +0.929840] | +0.278078 [+0.233926, +0.322231] | +0.894083 [+0.871713, +0.916453] | +0.210811 [+0.178643, +0.242979] |
| Maze6 | +0.916679 [+0.908094, +0.925263] | +0.255330 [+0.204266, +0.306395] | +0.847556 [+0.782629, +0.912483] | +0.214865 [+0.138720, +0.291009] |
| Maze7 | +0.956756 [+0.941715, +0.971797] | +0.387426 [+0.283029, +0.491824] | +0.866588 [+0.849527, +0.883648] | +0.242338 [+0.164040, +0.320636] |
| Woods14 | +0.965827 [+0.955968, +0.975687] | +0.092982 [+0.031094, +0.154871] | +0.856643 [+0.829535, +0.883751] | +0.141813 [+0.073335, +0.210291] |
| MazeMA | +0.437842 [+0.396644, +0.479039] | +0.020926 [-0.066830, +0.108682] | +0.483985 [+0.414163, +0.553806] | +0.056296 [-0.021277, +0.133870] |

| Maze | S+1 - S F | S+1 - S estimate_minus_q | E+1 - E F | E+1 - E estimate_minus_q |
|---|---|---|---|---|
| Maze4 | +0.559259 [+0.489146, +0.629372] | -167.133132 [-196.996755, -137.269509] | +0.494944 [+0.435924, +0.553965] | +48.592370 [+13.525606, +83.659133] |
| Maze5 | +0.581907 [+0.556430, +0.607383] | -114.479856 [-116.719631, -112.240081] | +0.546922 [+0.511614, +0.582230] | +110.894867 [+95.593603, +126.196131] |
| Maze6 | +0.544369 [+0.497230, +0.591508] | -105.640818 [-107.372771, -103.908865] | +0.515090 [+0.439330, +0.590850] | +140.957991 [+111.110638, +170.805344] |
| Maze7 | +0.560319 [+0.467944, +0.652695] | -131.966647 [-136.128748, -127.804547] | +0.463875 [+0.392464, +0.535287] | +82.463286 [+70.444473, +94.482100] |
| Woods14 | +0.302339 [+0.237325, +0.367354] | -162.873636 [-178.593982, -147.153289] | +0.359942 [+0.281616, +0.438267] | +134.447469 [+95.055699, +173.839240] |
| MazeMA | +0.169630 [+0.101451, +0.237808] | -53.922878 [-65.556919, -42.288838] | +0.201296 [+0.110939, +0.291653] | +95.957143 [+44.255792, +147.658495] |

| Maze | S+1 - S estimate_above_v | S+1 - S within_start_sd_estimate | E+1 - E estimate_above_v | E+1 - E within_start_sd_estimate |
|---|---|---|---|---|
| Maze4 | -0.822163 [-0.827060, -0.817267] | +42.932707 [+41.970663, +43.894751] | -0.010229 [-0.021867, +0.001408] | +28.470741 [+25.620567, +31.320916] |
| Maze5 | -0.822973 [-0.834665, -0.811281] | +53.165982 [+52.308017, +54.023947] | -0.011562 [-0.019830, -0.003293] | +40.915647 [+38.180943, +43.650352] |
| Maze6 | -0.792718 [-0.804036, -0.781399] | +53.975870 [+53.146814, +54.804926] | -0.008408 [-0.023083, +0.006266] | +44.401796 [+38.852678, +49.950915] |
| Maze7 | -0.811863 [-0.826914, -0.796811] | +68.635913 [+67.862833, +69.408993] | -0.104495 [-0.137785, -0.071205] | +59.624140 [+56.846122, +62.402158] |
| Woods14 | -0.770760 [-0.805308, -0.736212] | +128.557779 [+125.887446, +131.228113] | -0.178655 [-0.249071, -0.108239] | +121.209096 [+107.349143, +135.069048] |
| MazeMA | -0.323148 [-0.352996, -0.293300] | +47.163827 [+42.699020, +51.628635] | +0.180741 [+0.046047, +0.315435] | +70.934665 [+46.893136, +94.976194] |

The registered joint mechanism rule for S+1 - S is met: both slope
and F_mod intervals are above zero on Maze4, Maze5, Maze6, Maze7 (4 of Maze4--7;
at least three required).

The registered joint mechanism rule for E+1 - E is met: both slope
and F_mod intervals are above zero on Maze4, Maze5, Maze6, Maze7 (4 of Maze4--7;
at least three required).

### Training curves and reproduction

The requested F and F_mod curves are explicitly post hoc: pooled seeds42--46 at
every registered checkpoint, four arms E/E+1/S/S+1, means with marginal 95% t(4)
intervals. These are pointwise bands, without a whole-curve claim. There are six
maze figure pairs and one six-maze overview, each exported as PNG and SVG. The
finite registered horizons do not establish convergence. No new comparison with
ACS2 or R was performed.

Raw rows, ledgers, accounting, source/reference checks, full 120-contrast CSV/JSON,
seed metrics and figures live outside Git at `~/tu_runs/per-goal-reward/` on the
cluster and `~/Desktop/tu-runs/per-goal-reward/` locally, with independent SHA-256
verification of every archive file in both copies. Within `study/analysis/`,
`registered-comparisons.csv` and `registered-decisions.json` contain the registered
results; `output-scope.json` labels ancillary seed-export columns as post hoc.
The inherited `D_tie_*` export names are compatibility labels. In E+1/S+1 they
measure action changes where both winner profiles contain at least one classifier
without a goal attribute in its condition. They do not establish action-score ties:
even such a classifier uses r(goal), so scores can reverse without a tie. The
numerator uses products of pair weights for eligible same-start, different-goal,
disjoint-optimal-action pairs; `D_tie_implied` divides by all eligible pair weight,
`D_tie_share` by `D_different_weight`. Losing-action scores are absent from the
profiles, so actual cross-action tie frequency cannot be recovered from them.
The mechanism JSON and its CSV companion `output-scope.json` carry this warning.
Winner goal-attribute shares describe condition syntax, with equal credit across
top-scoring winning macroclassifiers and zero fallback credit. They are not shares
of decisions depending on the goal; an omitted goal attribute does not prevent
goal-dependent reward values. Earlier protocols retain their original definitions.
`post-hoc-curves.csv`, `post-hoc-curve-summary.csv` and `figures/` contain
the labelled curves. [Execution and reproduction](../experiments/per-goal-reward/README.md)
document the approval, immutable binary and the verification/analysis entry points.
Validation at `8a4a314`: Rust 383, Python 463, P9 learning columns byte-identical,
and 22 pre-existing clippy warnings with none added.

## Per-goal reward ablation on the full maze set

The [approved registration](../experiments/per-goal-reward-ablation/plan.json)
compares six arms on 28 mazes at seeds 42–61. The 2,760 new runs cover all six
arms on 22 ALCS tasks and ACS2 r(g) on the six original tasks. The other five
arms on the original tasks contribute 600 verified archive runs. The budgets
are 2M interactions and 4M on Woods14. Seeds 42–46 carry per-pair records.

ACS2 r(g) uses the same delayed online update and transition model as ACS2.
The current goal selects the reward and immediate-reward entries for greedy
action choice, bootstrap, reward updates and first-decision records. Offspring
inherit all entries, and covering and general rules initialize goal entries
with the corresponding ACS2 defaults. The online arm requires GA to be disabled
and rejects restore. The one-goal differential runs the new online path.

`maze-pairs-v1` serves the original six; `alcs-maze-pairs-v1` serves the new
tasks. Pairs stay inside a connected component, and the component diameter
determines the cap. MazeF1, MazeF2 and Woods100 use the registered fallback
split. The test block uses exact random-policy floors and ceilings. The two
groups contain nine mazes without observation aliasing and nineteen with it.
The grouping uses duplicate eight-neighbour observations on walkable cells.
Research task IDs and geometry additions are separate from the benchmark and P9
lists. The ALCS audit includes the three recorded deviations of benchmark
geometries from the pinned source files.

The primary measure is the equally weighted mean of test success over the
registered checkpoints within each seed. The final measure uses the last
checkpoint. Both interactions are differences of paired differences within
seed. Inference is marginal paired 95% t(19), with verdicts per aliasing group.
The `floor` label excludes both measures from verdict counts, `too easy`
excludes the primary measure, and a contrast-specific `ceiling` excludes the
final measure. All maze rows appear in the tables. The sustained-0.95 point
uses the first registered checkpoint from which the mean remains at least
0.95, through the final checkpoint.

### Registered ablation results

The entries give the verdict followed by `A+/A−/n`. No maze received
`floor` or `too easy`. The four final contrasts affected by `ceiling` have
one counted maze without aliasing, MazeMA. MazeD also has a ceiling for
E+1 − ACS2 r(g) and memory × values.

| Contrast | Primary, no aliasing | Primary, aliasing | Final, no aliasing | Final, aliasing |
|---|---|---|---|---|
| ACS2 r(g) − ACS2 | improves 9/0/9 | improves 19/0/19 | improves 9/0/9 | improves 19/0/19 |
| E+1 − E | improves 9/0/9 | improves 19/0/19 | improves 9/0/9 | improves 19/0/19 |
| S+1 − S | improves 9/0/9 | improves 19/0/19 | improves 9/0/9 | improves 19/0/19 |
| E+1 − ACS2 r(g) | improves 8/0/9 | mixed 9/3/19 | no clear effect 0/0/1 | mixed 1/2/18 |
| S+1 − E+1 | improves 6/0/9 | improves 19/0/19 | worsens 0/1/1 | mixed 11/3/19 |
| Memory × values | more with memory 7/0/9 | mixed 6/2/19 | no clear difference 0/0/1 | mixed 6/1/18 |
| Copies × values | mixed 1/3/9 | more from values 14/0/19 | less from values 0/1/1 | no clear difference 0/8/19 |

Per-goal values improve each base arm on every maze in both measures, including
the online arm without replay. The nonsaturated final contrasts for S+1 − E+1
and copies × values without aliasing each use the single remaining MazeMA
interval. When both per-goal arms approach the ceiling their difference becomes
small, and the shared-value arm difference dominates the interaction. The
earlier study's 36 overlapping intervals reproduce bit for bit.

The three per-goal arms each reach sustained 0.95 on eight of nine mazes
without aliasing. In the aliasing group, ACS2 r(g) reaches it on MazeD at 1M
and E+1 on MazeD at 300k. The tables give the point or `not reached` for
every maze and arm.

### Execution and artifacts

The last allocation finished on 2026-11-16. `sacct` charges 3,522,387 CPU-s
to the grid and 12,965 CPU-s to the pilots (982.042222 CPU-h of 3,583 combined),
with zero remaining reservations. The final archive audit allocated another
199 CPU-s. A SLURM metadata timeout before measurement
caused 30 failed and 12 cancelled first attempts. All 42 recovered at their
original limits and the first attempts remain in the ledger. The twelve
MazeE2 and MazeE3 scouts passed their individual cost gates before the
remaining 228 runs entered the queue.

The [execution and analysis tools](../experiments/per-goal-reward-ablation/README.md)
verify 2,760 new runs and 600 full archive references. The evidence includes all
392 maze-level intervals, verdict counts for both groups and pooled counts,
27,000 analyzed checkpoints, secondary measures and allocation/peak-memory
tables. Figures show all six arms for each maze at registered checkpoints,
with grouped PDFs by aliasing. The study archive lives under
`~/tu_runs/per-goal-reward-ablation/` on WCSS and
`~/Desktop/tu-runs/per-goal-reward-ablation/` locally. The two complete
measurement copies have identical SHA-256 manifests for all 30,554 files.

## Trajectory utility measures on shortened hindsight replay

The [registered study](../experiments/trajectory-utility-measures/plan.json)
compares Mean value, Trial update and Random goal on 28 mazes at seeds 42–61.
It includes 1,680 full ACS2-TUHER runs and the 560 original S+1 reference runs.
The ablation supplies the held-out pairs, budgets, checkpoints and observation
aliasing groups. Seeds 42–46 carry per-pair records.

Each replay draw samples a stored transition. The three equally probable
routes use its own goal, shortened future hindsight, or the episode's
assigned utility goal. A relabeling that fails counterfactual admissibility
falls back to the episode's goal. Every draw uses the S+1 ALP and RL update.
The TU arms evaluate assignments at insertion and on a TU draw when an
assignment is more than 2,000 interactions old. They sample up to eight
admissible goals observed in training with a dedicated random stream.
Mean value averages the action values along the admissible
prefix. Trial update averages the value gain over the episode's states after
a reverse update pass on a private copy of one goal's value entries. Random
goal selects uniformly from the sampled candidates. Utility CPU and work
counters are recorded separately from learning.

### Registered test success

The primary measure averages held-out test success equally over checkpoints
within each seed. The final measure uses the last checkpoint. Each maze and
measure has a paired marginal 95% t(19) interval. The table gives the
registered verdict and `A+/A−/n`. The `floor` and `too_easy` labels each
apply to zero mazes. The final `ceiling` rule leaves one counted maze per
contrast without aliasing.

| Contrast | Primary, no aliasing | Primary, aliasing | Final, no aliasing | Final, aliasing |
|---|---|---|---|---|
| Mean value − Random goal | mixed 1/4/9 | mixed 3/4/19 | no clear effect 0/0/1 | no clear effect 0/1/18 |
| Trial update − Random goal | mixed 1/3/9 | no clear effect 0/7/19 | no clear effect 0/0/1 | worsens 0/10/19 |
| Trial update − Mean value | mixed 2/1/9 | no clear effect 0/8/19 | no clear effect 0/0/1 | worsens 0/11/19 |
| Random goal − S+1 | improves 7/0/9 | mixed 6/9/19 | no clear effect 0/0/1 | mixed 7/6/19 |
| Mean value − S+1 | improves 5/0/9 | mixed 4/7/19 | no clear effect 0/0/1 | mixed 5/3/19 |
| Trial update − S+1 | no clear effect 4/0/9 | mixed 2/10/19 | no clear effect 0/0/1 | mixed 1/9/19 |

The registered selection rule carries Mean value to the proportion study.
Across the full runs, Trial update uses 1.237 times the process CPU and 1.622
times the utility evaluation CPU of Mean value. Descriptively, each arm
reaches sustained 0.95 test success on eight of nine mazes without aliasing.
With aliasing, the counts are two for Mean value, one for Trial update, two
for Random goal and zero for S+1.

### Execution and artifacts

The last allocation finished on 2026-11-21. The pilot, initial grid and
recovery used 33,177, 1,743,129 and 1,164,918 allocated CPU-seconds,
respectively. The cumulative charge was 817.006667 of 2,000 CPU-hours.
A deadline for MazeE2 Mean value seed 43 stopped nine other active
measurements and cancelled 76 dependent allocations before start. All
86 incomplete cells finished with the approved 14-hour retry limits and
the pinned measurement binary from `bb9a9e4`. The 70 checkpoints saved
before STOP and the 216 extended pilot checkpoints reproduce bit for bit
in the compared deterministic fields.

The [execution and analysis tools](../experiments/trajectory-utility-measures/README.md)
verify 2,240 full runs and 18,000 test checkpoints. The archive includes
all 336 intervals, group verdicts, pooled counts, secondary measurements and
success figures for all four arms. Raw files and accounting are stored
under `~/tu_runs/trajectory-utility-measures/` on WCSS and
`~/Desktop/tu-runs/trajectory-utility-measures/` locally. The pilot, stopped
grid and recovery copies have matching SHA-256 manifests for 18,667 files.

## Fixed trajectory utility shares on shortened hindsight replay

The [registered plan](../experiments/trajectory-utility-proportions/final-plan.json)
compares Mean value and Random goal at requested TU shares λ = 1/4, 3/4 and 1
across the 28 mazes and seeds 42–61. S+1 supplies λ = 0, and both archived
trajectory utility arms supply λ = 1/2. Each replay draw uses the episode goal
with probability 1/3, shortened hindsight with probability 2(1 − λ)/3, and
the assigned TU goal with probability 2λ/3. The S+1 update and admissibility
fallback apply throughout. Requested and realized shares are recorded separately.

The primary measure averages test success over registered checkpoints within
each seed. The final measure uses the last checkpoint. Each maze has a paired
marginal 95% t(19) interval. The primary matched-share contrast between Mean
value and Random goal gives the following verdicts and `A+/A−/n` counts.

| λ | Without observation aliasing | With observation aliasing |
|---|---|---|
| 1/4 | no clear effect 0/2/9 | mixed 1/3/19 |
| 3/4 | no clear effect 0/4/9 | mixed 4/6/19 |
| 1 | worsens 0/8/9 | worsens 0/13/19 |

On the primary measure without aliasing, Random goal improves over S+1 at
λ = 1/4 (5/0/9) and 3/4 (7/0/9). The validation-only rule selects λ = 1/2
without aliasing (0.748599) and λ = 1/4 with aliasing (0.628845) for the
adaptive study. It uses Mean value scores averaged over checkpoints, seeds,
and mazes within each group, with the smaller share winning ties within 1e−12.

The additional 100-step test rollout starts with the registered-cap rollout's
state and evaluation stream. It uses the exact 100-step random-policy floor.
The `too_easy` label for the 100-step verdicts comes from original ACS2 at the
registered cap in the ablation. Seven mazes with aliasing meet the 100-step
floor rule. The archive includes both caps' success, capped steps and ratios to
the same pairs' mean shortest path. It also includes registered-cap speed
thresholds and per-maze medians of the paired process and utility CPU ratios
to the S+1 process CPU.

The last allocation finished on 2026-11-27. The analysis covers 3,360 new-arm
runs and 1,680 archived references. The 105 full pilot runs, 3,178 first-grid
runs and 77 recovery runs all used the pilot binary from `8ea47c0`. A deadline
for MazeE3 Random goal at λ = 1/4, seed 43, stopped 19 other measurements and
left 57 jobs cancelled before start. The approved 14-hour allocations completed
all 77 cells. The 378 extended pilot checkpoints and 127 checkpoints saved
before STOP match bit for bit in the compared deterministic fields. Slurm
charged 5,036,362 CPU-seconds, or 1,398.989444 of 5,000 CPU-hours, across all
attempts and the pilot.

The [execution and analysis tools](../experiments/trajectory-utility-proportions/README.md)
produce 672 paired intervals, descriptive tables, checkpoint curves for all
nine arms, and primary test success by share and aliasing group. The archive
under `~/tu_runs/trajectory-utility-proportions/` on WCSS and
`~/Desktop/tu-runs/trajectory-utility-proportions/` locally has matching
checksums for 36,009 files across the pilot, stopped grid and recovery.

## First decisions and value errors under trajectory utility copies by start-goal distance

This analysis is post hoc relative to every run it reads and describes
associations in stored rows. It runs no learning. The
[registered plan](../experiments/trajectory-utility-pair-decisions/plan.json)
was committed in `5dbf4b5` before any measure was computed. It lists the
5,600 input files with their SHA-256 and the predictions. The analysis ran at
`c06c2f1`. Sources are the original archives selected as in the fixed-share
analysis: E+1 and S+1 from the ablation index, with the six pyalcs mazes from
the per-goal-reward archive. Mean value and Random goal at λ = 1/2 come from
the trajectory utility measures index. The λ = 1/4, 3/4 and 1 arms come from
`measured_sources` over the pilot, first submission and recovery. Trial update
is not carried.

Measures use the registered test block of each maze at the registered cap L,
seeds 42–46, at every checkpoint. Q* and V* come from `acs2-maze-truth` at L
and are attached by the unchanged `per-pair-diagnostics` code. F is the
optimal-first-action rate over non-fallback decisions. The value error is the
recorded estimate minus Q* of the chosen action over all pairs. Overestimation
is an estimate above V* over non-fallback decisions. Pairs are grouped by
shortest distance: 1–2, 3–4, 5–6 and 7 or more. Pooled views give each pair
weight 1 across the mazes of an aliasing group; the 4M point is Woods14 alone.
Comparisons are per-seed differences of pooled measures, with t(4) intervals.
No registered test pair lies beyond L. The seed mean of the fallback share stays at
or below 0.026 in every distance-bin cell; single seeds reach 0.064.

A prediction cell is supported when its interval lies on the predicted side of
zero, contradicted when it lies on the other side, and inconclusive otherwise.
All five predictions concern mazes without aliasing.

| Prediction | Cells | Supported | Contradicted | Inconclusive |
|---|---:|---:|---:|---:|
| P1: R − S+1 in F > 0, d ≥ 5, 30k and 100k, λ = 1/2 and 3/4 | 8 | 5 | 0 | 3 |
| P2: R − S+1 in value error > 0, same cells | 8 | 2 | 4 | 2 |
| P3: R − S+1 in F < 0, d ≤ 4, 1k–10k, λ = 1 | 6 | 5 | 1 | 0 |
| P4: S+1 − E+1 in F > 0, d ≤ 4, 1k–10k | 6 | 5 | 0 | 1 |
| P5: R − M in F > 0, d ≥ 5, 30k and 100k, λ = 3/4 | 4 | 2 | 0 | 2 |

Without aliasing, every P1 cell at 100k is supported, for example
+0.240 [0.186, 0.294] for λ = 3/4 on 5–6 steps. At 30k only λ = 3/4 on 7 or
more steps is supported. P2 is contradicted at 30k in all four cells: Random
goal's estimates lie further below Q* than those of S+1. At 100k the
difference is positive on 7 or more steps and inconclusive on 5–6 steps. At
30k and 100k every arm's mean error on pairs of 5 or more steps is below −467;
S+1 has −508 on 7 or more steps at 100k. At λ = 1/2 and 3/4 the absolute
error of Random goal is larger than that of S+1 from 3k to 30k in every
distance bin. P3's contradicted cell is 3–4 steps at 10k. P5
is supported at 100k and inconclusive at 30k.

With aliasing, S+1 − E+1 in F is positive on 1–4 steps at every checkpoint
from 3k to 300k. Random goal at λ = 1/2 has a larger absolute error than S+1
at every distance and checkpoint from 3k to 300k, and fewer overestimated
decisions from 10k onward.

The rows also record copy counters. Random goal reaches about 0.12 of its
assigned goals in the trajectory and Mean value about 0.47–0.56 (group medians
at 100k). Neither E+1 nor S+1 records the TU counters; both record the
realized relabeled share and the replay fallbacks. The execution commands are
in the [study README](../experiments/trajectory-utility-pair-decisions/README.md).
Outputs, including per-maze tables and exact-distance views, are under
`~/Desktop/tu-runs/trajectory-utility-pair-decisions/`.

## Reached and unreached goals in trajectory utility copies

The [study draft](../experiments/trajectory-utility-goal-reach/plan.json),
[dose-control amendment](../experiments/trajectory-utility-goal-reach/dose-control-amendment.json)
and [amended plan](../experiments/trajectory-utility-goal-reach/amended-final-plan.json)
register five arms on nine mazes without aliasing, seeds 42–61. Random goal
at λ = 3/4 requests half of all replay draws on the TU route. Unreached and
reached restrict its candidate pool using only the stored episode. A reached
goal admits only transitions before its first reach. The matched arm restricts
goals as in unreached and adds a separate fallback draw with per-maze probability
`q_m = 1 − s_m/u_m`, calibrated at 100k on seed 42. A forced fallback is counted
separately and its writes go to the original route. All five arms record actual
draws, per-goal value writes by route, reward-carrying writes, and the lookahead
to the first reach of the copy goal, with a separate count for unreached goals.
The λ = 0 arm records the same counters on S+1.

The primary score is the within-seed mean of every registered checkpoint's test
success at the registered cap. The final score uses the last checkpoint. The
five registered contrasts use paired marginal 95% t(19) intervals. Counts
are `A+ / A− / n` after applying the registered floor, too-easy and joint ceiling
rules. Only MazeMA contributes to the final verdicts under the joint ceiling
rule. The tables retain every maze, including excluded cells.

| Contrast | Primary | Final |
|---|---|---|
| 1. Unreached − reached | Improves (5 / 0 / 9) | Improves (1 / 0 / 1) |
| 2. Unreached − S+1 | Improves (7 / 0 / 9) | Improves (1 / 0 / 1) |
| 3. Reached − S+1 | No clear effect (1 / 0 / 9) | No clear effect (0 / 0 / 1) |
| 4. Matched − reached | No clear effect (2 / 0 / 9) | Improves (1 / 0 / 1) |
| 5. Unreached − matched | No clear effect (4 / 0 / 9) | No clear effect (0 / 0 / 1) |

The distance analysis reuses the pair-decisions definitions of F, signed error
against the chosen action's Q*, and success. Each test pair has equal weight
within a seed, distance bin and checkpoint. Contrasts 1–5 use t(19). Unreached,
reached and matched each use t(4) against archived E+1 on seeds 42–46.

| Predictions reported together | Supported / contradicted / inconclusive | Mean differences and realized TU shares |
|---|---|---|
| G1 and G5, success at 100k over 5–6 and 7+ steps | G1 2 / 0 / 0, G5 2 / 0 / 0 | G1 +0.207 and +0.302, G5 +0.173 and +0.248. Shares (unreached, reached, matched) were (0.500, 0.238, 0.239) and (0.500, 0.221, 0.222). |
| G2, success at 100k over 5–6 and 7+ steps | 2 / 0 / 0 | +0.321 and +0.415, unreached about 0.500 and S+1 at 0. |
| G3 and G6, F over 1–2 steps | G3 3 / 0 / 0, G6 2 / 0 / 0 | G3 +0.030, +0.033 and +0.031 at 1k, 3k and 10k. G6 +0.042 and +0.056 at 3k and 10k. Shares (unreached, reached, matched) were (0.472, 0.176, 0.226), (0.489, 0.211, 0.235) and (0.497, 0.229, 0.239). At 3k matched − reached was +0.024 pooled, +0.018 on Maze4 and +0.021 on MazeA ALCS. |
| G4, difference in rank correlation at 100k | 9 / 0 / 0, supported under the registered five-maze threshold | Every paired interval for Spearman's ρ (S+1 − unreached) lies below zero. |

The realized shares in the distance view use maze weights proportional to test
pair counts in the bin. At 100k they are close for matched and reached, and the
far-pair success advantage persists. The 3k gap limits the early interpretation
as an equal-dose comparison. At 1k the descriptive matched − reached difference
in F is −0.041 [−0.059, −0.023], with the shares shown above.

The measurement executable was built from `7ca347d` (SHA-256
`6dec0a04e205564bcd15c45bf1065c05e5281b4397cdee76c35d641e7b74d1c7`).
The completed grid contains 855 allocations and the 45 full seed-42 runs from
the amended pilot. All 360 control runs matched the original 6b and S+1 archives
before analysis, across 2,920 rows and 505,345 archived per-pair records. The
6b comparison covers both caps and S+1 its archived cap. Slurm charged
112,386 CPU-seconds (31.218333 CPU-hours) including both pilots and the stopped
first submission. That submission encountered the 500-job account limit.
The approved recovery used two waves. Completed accounting for the 420 tasks
in wave one replaced the expired scheduler dependency at the wave boundary.

The raw copies and accounting are under
`~/Desktop/tu-runs/trajectory-utility-goal-reach/`. The
[study directory](../experiments/trajectory-utility-goal-reach/) contains the
reconstruction scripts and its [README](../experiments/trajectory-utility-goal-reach/README.md)
gives the commands. The `stage2-analysis`
tables retain realized shares, matched minus reached at each checkpoint,
counters, both test caps, failure-charged mean steps relative to shortest
paths, threshold crossings, costs, and the per-seed rank correlations.
The paired confidence intervals and separate t(4) distance view are plotted
under `stage2-figures`.

## Adaptive and scheduled shares for trajectory utility

The adaptive Random goal agent updates an exponential mean of its own training
episode successes with α = 0.01. When it stores an episode it clips the updated
mean to [0.1, 0.9] and uses that λ for the episode's replay draws. The scheduled
agent uses a per-maze table indexed by the episode's ending interaction count.
The table gives equal weight to seeds 42–46 and weights λ by draws within each
seed and nominal checkpoint interval. Both arms use the archived Random goal
routes and the S+1 update rule. The fixed references are λ = 1/2 without
aliasing and λ = 1/4 with aliasing. [Registration and frozen schedule](../experiments/trajectory-utility-adaptive-share/)

The complete study covers 1,120 new-arm runs on 28 mazes, seeds 42–61, with
per-pair records at the registered and 100-step test caps. It reuses 1,120
archived fixed-share and S+1 runs. Primary success gives equal weight to the
registered checkpoints within seed. Final success uses the last checkpoint.
Each contrast uses paired marginal 95% t(19) intervals. Counts are positive
intervals / negative intervals / mazes assessed after the registered exclusions.

| Contrast at the registered cap | Primary without aliasing | Primary with aliasing | Final without aliasing | Final with aliasing |
|---|---|---|---|---|
| Adaptive − fixed | No clear effect (0/2/9) | No clear effect (1/0/19) | No clear effect (0/0/1) | No clear effect (0/0/19) |
| Adaptive − scheduled | No clear effect (0/0/9) | Mixed (1/1/19) | No clear effect (0/0/1) | No clear effect (0/2/19) |
| Scheduled − fixed | No clear effect (0/0/9) | No clear effect (0/1/19) | No clear effect (0/0/1) | No clear effect (0/0/19) |
| Adaptive − S+1 | Improves (5/0/9) | Mixed (5/2/19) | No clear effect (0/0/1) | Mixed (2/2/19) |

Every registered 100-step group verdict is no clear effect. The random-floor
rule leaves 12 of 19 aliasing mazes at this cap. On the validation block,
the carry rule selects the fixed share without aliasing (0.753618) and the
adaptive arm with aliasing (0.629307 versus 0.628556 for the fixed share).
The group mean success curves and distance contrasts are descriptive. Distance
contrasts use F, signed error against Q* and success, with 20 seeds for
adaptive − scheduled and five for the archived references.

Counts for T1 are 6 supported, 1 contradicted and 28 inconclusive, with 21
excluded by the λ threshold. T2 has 10 supported, 0 contradicted and 14
inconclusive, with 3 excluded. At 100k, unreached TU goals have a greater
mean distance from copied-transition starts than both reached TU and hindsight
goals on all nine mazes without aliasing. The registered comparison weights
each draw once and clears the five-maze threshold. The tables also report
the write-weighted distances descriptively.

The grid retained the executable from `9c5f8df` with SHA-256
`77aa9d0a093172e73e3ecd077dab2d926f6d91b32b1662bd4308dc409a3c3ffd`.
The 93 restarted runs reproduced all 203 complete pre-STOP rows in binary64,
including the recorded pairs. Slurm charged 1,923,002 CPU-seconds across the
pilot, stopped grid and completed restart. The two verified raw copies and
the analysis tables, checks and figures are under
`~/tu_runs/trajectory-utility-adaptive-share/` on WCSS and
`~/Desktop/tu-runs/trajectory-utility-adaptive-share/` locally.

## ALP in trajectory-utility copies

The study keeps K = 8, F = 2000, Random goal and λ = 1/2 in both aliasing
groups. The original, hindsight and TU routes each have requested probability
1/3. Every draw takes one RL step for its goal. The two measured settings
change the ALP step of realized TU copies. Values only omits ALP. Episode-goal
ALP applies ALP to the stored episode's own goal before taking the TU goal's
RL step on the resulting population. The paired comparisons use the archived
6a full step and S+1 across 28 mazes and seeds 42–61. [Registration](../experiments/trajectory-utility-alp-ablation/final-plan.json)

The four contrasts are full step minus values only, full step minus
episode-goal ALP, episode-goal ALP minus values only, and values only minus
S+1. The first is decomposed into the second and third at each maze, seed
and success measure. The 100-step comparison is the third contrast. The
100-step full-step results describe five pilot seeds (42–46). The dose
check compares mean realized TU shares from 10,000 steps. The share is
TU requests minus TU fallbacks, divided by all draws. The registered limit
on the absolute difference from the full step is 0.03.

Without aliasing, the primary success measure improves for both the full
step and episode-goal ALP against values only (5 positive, 0 negative, 9
eligible mazes each). The result identifies a contribution from adding ALP.
The goal contrast is inconclusive (0/0/9). At the final checkpoint, a single
maze is eligible for each contrast and all four counts are 0/0/1. At 100
steps, episode-goal ALP again improves primary success (5/0/9).

With aliasing, the primary counts for the four contrasts are 8/0/19,
8/0/19, 3/1/19, and 2/11/19. Their final counts are 8/2/19, 6/1/18,
2/1/19, and 2/3/19. The 100-step comparison has counts of 2/0/9 for
primary and 3/0/9 for final success. The registered rule yields no group
direction for these comparisons. Values only does not establish a TU
gain over S+1 in either group. Every decomposition residual was zero in
1,120 checks. No maze-arm pair exceeded the dose limit. The largest
absolute share difference was 0.0014004 on Woods101 at 10,000 steps.

The grid finished all 1,064 registered post-pilot runs. It retained 151
verified completions from stopped attempts and finished the other 913 from
operations commit `cb991ebaa5825e1e2d39aa61f80e927f9d9da92c`. The pilot and
grid used measurement commit `a1a185a` and measurement binary SHA-256
`88455c619eda2bdcbf21298f7cb4a9f86943f2b998444aa8b1cfa790c123efc4`.
Slurm charged 1,732,227 CPU-seconds (481.174167 CPU-hours) including the pilot
and every attempt. The final accounting has zero active reservations. Raw
results and accounting have verified copies under `~/tu_runs/trajectory-utility-alp-ablation/`
on WCSS and `~/Desktop/tu-runs/trajectory-utility-alp-ablation/` locally.
[Execution and reconstruction](../experiments/trajectory-utility-alp-ablation/README.md)

## Greedy probe signals for trajectory-utility shares

At a training episode boundary, the adaptive arm plays read-only greedy
episodes on training pairs while probe interactions are below 2% of training
interactions. Pair selection and greedy ties have their own streams. The
policy uses the checkpoint evaluator's change-anticipating classifiers and
the episode goal's values. A probe outcome updates the exponential mean
with α = 0.05. Episode storage clips the current mean to [0.1, 0.9] and
freezes λ for that episode's draws. The scheduled arm uses a per-maze
checkpoint table calibrated from the draw-weighted requested shares on seeds
42–46. Both arms keep the S+1 full copy and Random goal selection.

The primary comparison charges probe interactions to the adaptive arm. Each
point on that grid evaluates at the first episode boundary at which training
plus probe interactions reach the registered threshold. The secondary grid
uses the original training checkpoints. The schedule and the three archived
references use their original checkpoints on both grids. The study covers
1,120 full-budget new-arm runs on 28 mazes, seeds 42–61, and 1,680 archived
reference runs. The twelve pilot controls reproduce 72 registered rows,
including pair records. [Registration and execution](../experiments/trajectory-utility-greedy-share/README.md)

Primary success averages the registered checkpoints within seed. The table
lists mazes with paired marginal 95% t(19) intervals above zero, below zero,
and assessed after the registered exclusions, in that order.

| Primary contrast | Without aliasing, total | Without aliasing, training | With aliasing, total | With aliasing, training |
|---|---:|---:|---:|---:|
| Greedy adaptive − fixed | 0/0/9 | 1/0/9 | 3/7/19 | 5/6/19 |
| Greedy adaptive − greedy scheduled | 0/0/9 | 0/0/9 | 0/0/19 | 0/0/19 |
| Greedy scheduled − fixed | 1/0/9 | 1/0/9 | 5/7/19 | 5/7/19 |
| Greedy adaptive − training-success adaptive | 4/0/9 | 6/0/9 | 4/7/19 | 4/6/19 |
| Greedy adaptive − S+1 | 6/0/9 | 6/0/9 | 7/8/19 | 7/8/19 |

Without aliasing, the primary contrast with S+1 is 6/0/9 for greedy adaptive
on both grids. The archived Random goal arm at fixed λ = 1/2 also improves
over S+1 (7/0/9 in [the fixed-share study](#trajectory-utility-measures-on-shortened-hindsight-replay)).
The advantage over S+1 therefore cannot distinguish the greedy rule from a
fixed share. Greedy adaptive minus fixed is 0/0/9 at equal total interactions
and 1/0/9 at equal training interactions. The verdict is `not shown` on both
grids. The advantage over the training-success rule reaches the registered
criterion at equal training interactions. Charging probe interactions removes
that effect. A primary benefit from reacting to the run's own success was
not shown in either group. At 100 steps no contrast reaches a group-level
improvement or worsening. The validation-only carry rule selects greedy
scheduled without aliasing (0.754826) and the existing training-success
adaptive arm with aliasing (0.629307).

At 1k, 30k and 300k training steps, the mean requested interval λ for the
greedy rule is 0.115, 0.605 and 0.879 without aliasing. With aliasing it is
0.105, 0.644 and 0.695. The corresponding realized TU route shares at 300k
are 0.512 and 0.424. The checkpoint probe CPU denominator is elapsed
process time because the single-threaded rows record wall time. The
whole-run denominator is measured process CPU. The output also preserves
both success caps, speed and path-length comparisons, the descriptive time
and distance views, probe readings, realized shares and counters.

The grid completed all 952 post-pilot runs with the binary from `089f16d`.
It retained 238 completions on restart and reproduced 56 complete pre-STOP
rows from 16 interrupted runs, including their pair records. Slurm charged
1,419,718 CPU-seconds (394.366111 CPU-hours) with the pilot and every
attempt. The 11,691-file grid manifest was verified on the local copy. Raw
results and analysis are under `~/Desktop/tu-runs/trajectory-utility-greedy-share/`.
[Approved plan](../experiments/trajectory-utility-greedy-share/final-plan.json)

## Goal-conditioned action tables and state values

The [registration](../experiments/goal-value-baselines/registration.md)
uses 28 mazes, the held-pair protocols and training caps L from the
[per-goal ablation](../experiments/per-goal-reward-ablation/plan.json).
The same eight cell sensors and two desired goal coordinates define each
key. Aliased cells can still have identical keys. The task uses achieved
coordinates to score transitions. The policy has no access to them.

* `q_learning` updates Q(p, a) for the episode goal. The Kaelbling (1993)
  variant `q_learning_all_goals` scores the same transition for every goal
  except the one already reached before that move. Termination and reward
  are specific to each goal, including on the last episode step.
* `acs_svl` uses the ACS2 transition model and one value per entered
  perception, following Butz and Goldberg (2003), equations 2–6. After ALP
  it updates the entered value toward the immediate reward plus discounted
  maximum predicted successor value. Rule quality selects the prediction
  per action, including no change, with population order breaking ties.
  The greedy policy chooses among predicted actions by successor value.
  Rule reward fields play no part in prediction or value learning.
* All three learn online with uniform exploration at ε = 0.8, γ = 0.95
  and no GA or replay. Goal entry removes the bootstrap. Truncation retains
  it. The list uses β = 0.05. Tables record α in `agent_parameters.alpha`.
  Greedy tests at L and 100 use their own random stream for ties.

The 4,480 table runs span two variants, four rates and seeds 42–61.
The [list plan](../experiments/goal-value-baselines/plan.json) adds 532
runs to the 28 seed-42 measurements. The original 1,680 reference runs
reproduce both ablation scores for every seed. All measurements used for
the new agents come from binary `219f508d…` built at `f02b8fb`.

The primary score averages test success at L over checkpoints within seed.
Each cell below counts positive / negative marginal paired 95% t(19)
intervals / eligible mazes. A final point drops out if both means reach
0.99. A directional verdict requires at least half the eligible mazes
and no intervals in the opposite direction. Both signs give a mixed result.

| Difference | No aliasing, primary | No aliasing, final | Aliasing, primary | Aliasing, final |
|---|---|---|---|---|
| Q(0.05) − ACS2 | 9/0/9 | 9/0/9 | 19/0/19 | 19/0/19 |
| ACS2 r(g) − Q(0.05) | 1/8/9 | 1/1/2 | 2/13/19 | 2/10/18 |
| ACS2 r(g) − tuned Q | 1/8/9 | 1/1/2 | 2/13/19 | 2/10/18 |
| S+1 − tuned all-goals Q | 0/9/9 | 0/1/1 | 3/13/19 | 4/8/19 |
| ACS-SVL − ACS2 | 9/0/9 | 9/0/9 | 14/3/19 | 12/3/19 |
| ACS2 r(g) − ACS-SVL | 0/9/9 | 0/1/1 | 11/5/19 | 18/0/19 |

Validation at L on seeds 42–46 selected α = 0.9 for Q without aliasing
(0.768401 versus 0.768233 at 0.05). The remaining choices were 0.05,
so comparisons 2 and 3 coincide with aliasing. Q(0.05) improves over
ACS2 in both groups. Comparisons against r(g) are mixed. S+1 loses to
all-goals Q without aliasing, with only MazeMA eligible at the final point.
Mean value updates per step for S+1 and all-goals Q are 9.306 and 22.000
without aliasing, 24.518 and 23.842 with aliasing and 9.213 and 14.000
on MazeMA. The counts measure classifier–goal updates and table entries
respectively.

Without aliasing, state values outside the rules also resolve the conflict
between goals under the registered criterion. ACS2 r(g) loses to ACS-SVL
in both measures, with the final verdict resting on MazeMA alone.

Across the 19 mazes with aliasing, mean final test success is 0.482 for
ACS-SVL, 0.689 for ACS2 r(g) and 0.732 for Q(0.05). ACS-SVL versus ACS2
is mixed in both measures. At the final point, ACS-SVL finishes below
ACS2 on Maze10, MazeE3 and Woods101_5. The paired intervals include zero
on Littman57, MazeE2, Woods100 and Woods101. ACS2 r(g) versus ACS-SVL
is mixed on the primary score and favors r(g) at the final point, where
only the interval for Cassandra4x4 includes zero.

**Post hoc.** On MazeF2, the positive final intervals for ACS2 r(g) minus
Q(0.05) and tuned Q rest on one test pair, start (1,3) and goal (1,2).
Training with that goal never starts at (1,3). The only way into (1,3)
passes through (1,2), where the episode ends. Ordinary Q-learning therefore
never updates that row at any of the four rates. The all-goals variant
can update it during episodes with other goals.

All four MazeMA predictions hold. Final success is 100% for Q(0.05) and
ACS-SVL, 67.22% for ACS2 r(g) and 27.22% for ACS2. Both r(g) contrasts
are −32.78 percentage points [−33.60, −31.96]. Across the two designated
cells and eleven goals, ACS-SVL and Q(0.05) each solve 220/220 cases.
On the five shared seeds they solve 55/55 versus 20/55 for both archived
agents. These whole-agent comparisons leave the causal role of sharing
values across cells open.

For the early r(g) advantage prediction, 4 of 18 maze–checkpoint
intervals support it, 6 contradict it and 8 are inconclusive. For the
later Q advantage the counts are 14, 2 and 2. Holm adjustment over all
336 tests, including repeats and ceiling rows, retains 139 positive
and 93 negative contrasts. All eleven constant differences equal zero.

On MazeMA at the final checkpoint, the list has a mean of 224 values,
309 rules and knowledge 1.0000. The corresponding ACS2 r(g) means are
4,236.75 classifier–goal entries, 282.45 rules and knowledge 0.9998.
The list achieves 100% success with a mean 4.0444 steps in the
100-step test, equal to the mean shortest distance. Only the new
agents have the second test cap.

The [execution and checks](../experiments/goal-value-baselines/README.md)
cover paired scores, time, first actions, the 100-step test, costs and
plots. Under `goal-value-baselines/` in `~/tu_runs/` on WCSS and
`~/Desktop/tu-runs/` locally, the original inputs and list grid are
preserved in verified archives. The complete results are in
`stage2/report/tables/` with `figures/index.html`. Two runs of the same
generator produced byte-identical files. The cumulative charge
of 36.444444 CPU-hours includes all attempts and analysis.

## Value sharing on a common ACS2 population

On MazeMA, separating values by observation as well as goal raised final
test success to 100% in both training arms. A value per goal reached
66.67% under ACS2 moves and 67.22% under ACS2 r(g) moves. The respective
paired gains were 33.33 [32.58, 34.09] and 32.78 [31.96, 33.60] percentage
points. For the two cells (3, 2) and (3, 6), the separated policy chose
optimal first moves at both cells in 220/220 conflicting goal–seed cases
in each arm. The goal-only policy did so in 80/220 in each. This supports
the registered explanation that sharing over cells accounts for the
remaining MazeMA gap.

The [registration](../experiments/shared-population-valuations/registration.md)
and [rulings](../experiments/shared-population-valuations/addendum.md) fix
the scope of the readings. Each of 1,120 runs on 28 mazes, seeds 42–61,
uses one population. Only the arm's own policy chooses training actions.
After ALP, the same transition updates a scalar per rule, a value per
rule and goal, a value per rule and entire perception, a state list and
an action table. The sparse perception key contains the eight sensors and
goal. Children inherit entries before deletions shift indices. Frozen
evaluations use separate streams. The two active policies reproduce
the archived columns over 9,000 checkpoints, including 1,765,180
pair records for seeds 42–46. Later seeds have no archive pair records.
The Q(0.05) and ACS-SVL agent scores come from goal-value-baselines.

### Paired success differences

The primary measure averages checkpoints within seed. The final measure
uses the last checkpoint. Counts give positive / negative / eligible mazes
from marginal two-sided 95% paired t intervals across 20 seeds. Only the
final measure excludes a maze when both means reach 0.99. S denotes
moves_by_shared and G denotes moves_by_goal. Rows 1–5 use the protocol
cap L. Rows 6–9 compare whole agents at 100 steps. Q denotes the archived
Q agent and table denotes the passive Q valuation.

| Difference | Training | No aliasing, primary | No aliasing, final | Aliasing, primary | Aliasing, final |
|---|---|---|---|---|---|
| 1. goal − shared | S | 9/0/9 improves | 9/0/9 improves | 19/0/19 improves | 19/0/19 improves |
| 1. goal − shared | G | 9/0/9 improves | 9/0/9 improves | 19/0/19 improves | 19/0/19 improves |
| 2. observation_goal − goal | S | 9/0/9 improves | 1/0/1 improves | 19/0/19 improves | 3/1/18 mixed |
| 2. observation_goal − goal | G | 9/0/9 improves | 1/0/1 improves | 19/0/19 improves | 3/0/18 no clear effect |
| 3. table − observation_goal | S | 0/8/9 worsens | 0/1/1 worsens | 3/12/19 mixed | 8/3/19 mixed |
| 3. table − observation_goal | G | 0/8/9 worsens | 0/1/1 worsens | 6/10/19 mixed | 9/3/19 mixed |
| 4. state_list − table | S | 9/0/9 improves | 1/0/1 improves | 0/18/19 worsens | 0/19/19 worsens |
| 4. state_list − table | G | 9/0/9 improves | 1/0/1 improves | 1/17/19 mixed | 0/19/19 worsens |
| 5. Q − table | S | 1/6/9 mixed | 1/0/1 improves | 3/9/19 mixed | 6/2/19 mixed |
| 5. Q − table | G | 0/3/9 no clear effect | 1/0/1 improves | 0/14/19 worsens | 6/5/19 mixed |
| 6. r(g) − ACS2 | own | 9/0/9 improves | 9/0/9 improves | 19/0/19 improves | 19/0/19 improves |
| 7. r(g) − Q | own | 0/9/9 worsens | 0/1/1 worsens | 0/17/19 worsens | 4/8/18 mixed |
| 8. r(g) − ACS-SVL | own | 0/9/9 worsens | 0/1/1 worsens | 9/7/19 mixed | 17/0/19 improves |
| 9. ACS-SVL − ACS2 | own | 9/0/9 improves | 9/0/9 improves | 18/0/19 improves | 14/2/19 mixed |

The single eligible maze in the final column without aliasing is MazeMA
for 2, 7 and 8, and MazeF2 for 3–5. Removing the nine test pairs with untrainable
perceptions leaves no eligible final maze for 3–5 in that group. A lack
of clear evidence leaves a directional effect unestablished. Holm over
all 784 intervals retains 345 positive and 174 negative differences.
All 53 zero-variance differences have raw mean zero.

### Scope of the results

Separating goals improves success with the same rules and moves in both
groups and both measures under both training policies. At 30k steps
without aliasing under G, the nine-maze mean Q advantage over r(g)
was 27.83 percentage points. The terms in order 2, 3 and 5 were +32.95,
−3.86 and −1.26 points, or 118.41%, −13.87% and −4.54% of the gap.
The split follows the registered order of changes, from goal to
observation_goal, the table and Q. Another order could give other shares.
The paired interval for 2 minus 3 was +36.81 [36.11, 37.51] points.
Cell sharing therefore accounts for most of this gap. The other two
terms offset part of it.

At the final checkpoint with aliasing, the state list loses to the table
on all 19 mazes under each training policy. The loss persists with training
moves held fixed, which implicates valuation. This test leaves prediction,
the state values and the other components of the policy unresolved.
The decision view substitutes true successors while keeping the same set
of available predictions. It weights ties by the choice rule and excludes
242 unreachable ordered pairs on Woods101_5 and 392 on Woods102.
At the final checkpoint with aliasing, on seeds 42–46, reading V at the
true next perception raises the list's mean share of optimal best moves
over the 19 mazes from 67.40% to 68.60% under S and from 66.98% to
68.16% under G, against 83.33% and 84.34% for the table. It lowers the
share on 6 mazes under S and on 7 under G. Wrong predictions at the
moment of choice therefore explain a small part of this gap. This does
not cover predictions during learning, because V is updated through them.

In the 1,920 single-goal controls, shared and goal agree at every checkpoint.
At 300k on all eligible starts at L, shared reaches 100% on each of the
eight specified mazes without aliasing outside MazeMA. This is the scope
of the one-goal versus many-goal reading. On MazeMA the gain from separating
observations is 28.09 [27.14, 29.03] points. The registered 100-step means
retain the 20 eligible pairs without a path. A separate post hoc table
excludes them.

The [driver and analysis](../experiments/shared-population-valuations/README.md)
use the [frozen packing plan](../experiments/shared-population-valuations/plan.json).
Under shared-population-valuations in the WCSS and local result trees,
`tables/` holds the controls and `stage2/tables/` holds the paired results
and `figures/index.html`. Two generations matched byte for byte.
Both packed deliveries have verified copies. The cumulative charge was
71.770278 CPU-hours including the initial failed export and all analysis.

## Clippy — the determinism invariants, checked by machine

`clippy.toml` at the workspace root turns two claims this document makes into lints:

- **No `HashMap` or `HashSet` anywhere.** Their iteration order is randomized per process.
  "No container's iteration order became load-bearing" (checkpointing, above) is now checked
  rather than asserted.
- **No float function whose precision Rust documents as non-deterministic** — for `f64` and
  `f32`: `powi`, `powf`, the exponentials and logarithms, `cbrt`, `hypot`, and the
  trigonometric and hyperbolic families. The standard library states that their precision
  "varies by platform, Rust version, and can even differ within the same execution"; most
  call the platform libm. `sqrt` and `mul_add` are documented as correctly rounded and stay
  allowed. Squares are written as products.

The file affects `cargo clippy` only; no build, including the cluster's musl build, reads it. An
exception is made locally and in the open — `#[expect(clippy::disallowed_methods, reason = "…")]`
on code that feeds neither learning nor a reported number.

```bash
cargo clean --release -p acs2-core -p acs2-envs -p acs2-bench -p acs2-measure -p acs2-trajectory -p acs2-agents
cargo clippy --workspace --all-targets --release
```

**Clean first.** Cargo replays cached diagnostics for crates that did not change, and it does
not treat `clippy.toml` as an input. The first version of this section claimed zero violations
from a run that had only re-linted a freshly planted file; the rest was replayed from a cache
built before the rules existed. A run from clean on 2026-09-26 finds 22 warnings, none in code
added by the goal line:

- **5 violations**, all in files that predate the rules. `acs2-core/src/learning/ga.rs:65` squares quality with
  `powi(3)` on the learning path, and `acs2-bench/src/main.rs:99` and `acs2-bench/src/bin/mpx.rs:202` compute
  standard deviations with `powi(2)` — in P9 that is column 4, one of the columns compared
  byte for byte across machines. Bit-identity between the M1 and Bem2 has been measured on runs
  that use them, not guaranteed; LLVM lowers a small constant `powi` to multiplications, and
  writing them explicitly would be bit-identical under that lowering, but these files belong to
  the measured path of the multiplexer line. `acs2-envs/tests/performance_geometry.rs` uses a
  `HashSet` for membership only, never iterating it.
- **17 style and complexity warnings** — `acs2-core/src/learning/ga.rs`, the nine-argument `apply_alp`, `acs2-core/src/representation/mark.rs`,
  `acs2-core/src/representation/population.rs`, `acs2-envs/src/multiplexer.rs` and six test files. None concerns correctness.

All 22 stay on this branch because fixing them edits the measured path. Code added by the goal
line is held to zero.
