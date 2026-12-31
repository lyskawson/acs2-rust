# Experiment index

These directories contain registered protocols and analysis tools for the thesis line.
Raw rows, manifests, launch/accounting records, failed attempts, checksums and analysis
outputs live outside the repository. Learning runs use an authorized TU cluster clone;
analysis of archived rows can run locally. The multiplexer experiment/archive tooling
remains in `acs2-bench`, `slurm/`, `tools/` and `reports/`; its live state is
[`docs/AGENT_HANDOFF.md`](../docs/AGENT_HANDOFF.md).

| Directory | Question | Measurement | Result and data provenance |
|---|---|---|---|
| [`wall-move-control/`](wall-move-control/) | How much of G3 and G2 comes from random wall moves and false changes? | 1,120 runs with decisions at all checkpoints, seeds 42–61. | [Results](../docs/ARCHITECTURE.md#wall-moves-in-frozen-policies), [registration](wall-move-control/registration.md), [tables](wall-move-control/README.md). Both predictions hold without aliasing. Each intervention removes part of the corresponding difference. |
| [`value-sharing-diagnostics/`](value-sharing-diagnostics/) | How do frozen choices and success vary with wall moves, goal multiplicity and perceptual aliasing? | Post hoc, descriptive. 360 short runs plus two archived studies. | [Post hoc, descriptive associations](../docs/ARCHITECTURE.md#post-hoc-descriptive-diagnostics-of-value-sharing), [commands and tables](value-sharing-diagnostics/README.md). |
| [`value-and-rule-sharing/`](value-and-rule-sharing/) | Which value sharing matters, and what do generalized rules contribute with separate values? | Complete, 1,120 many-goal runs and 15 fixed-goal archive checks. | [Results](../docs/ARCHITECTURE.md#separating-value-sharing-from-rule-generalization), [registration](value-and-rule-sharing/registration.md), [execution](value-and-rule-sharing/README.md). Separating goals improves success with separate observations. Without aliasing, sharing the rule model across goals improves the checkpoint mean. Verified copies, 75.028333 CPU-hours for the grid, build and analysis. |
| [`shared-population-valuations/`](shared-population-valuations/) | What changes when five valuations share training moves and rules? | Complete, 1,120 multi-goal runs and 1,920 single-goal controls on 28 mazes, seeds 42–61. | [Results](../docs/ARCHITECTURE.md#value-sharing-on-a-common-acs2-population), [registration](shared-population-valuations/registration.md), [rulings](shared-population-valuations/addendum.md), [execution](shared-population-valuations/README.md). Separating goals improves both measures in both groups under both policies. Separating observations as well raises MazeMA final success to 100% in both arms. With aliasing, the state list loses to the table on all 19 mazes at the final point. Verified copies, 71.770278 CPU-hours including all attempts. |
| [`goal-value-baselines/`](goal-value-baselines/) | How do goal-conditioned Q tables and a list of state values compare with ACS2 and ACS2 r(g)? | Complete, 4,480 table runs, 560 ACS-SVL runs and 1,680 archived references on 28 mazes, seeds 42–61. | [Results](../docs/ARCHITECTURE.md#goal-conditioned-action-tables-and-state-values), [registration](goal-value-baselines/registration.md), [execution](goal-value-baselines/README.md). Q(0.05) improves over ACS2 in both groups. Without aliasing ACS-SVL beats r(g) in both measures, with only MazeMA eligible at the final point. With aliasing, ACS2 r(g) versus ACS-SVL is mixed on the primary measure (11/5/19) and favors r(g) at the final point (18/0/19). Verified copies, 36.444444 CPU-hours including attempts and analysis. |
| [`trajectory-utility-greedy-share/`](trajectory-utility-greedy-share/) | Does read-only greedy success improve TU share selection once its probe interactions count? | Complete. Two new arms on 28 mazes, seeds 42–61, with 1,120 full-budget runs, 12 identity controls, 1,680 archived references, and separate total- and training-interaction grids. | Without aliasing, the primary advantage over S+1 does not distinguish greedy adaptive (6/0/9 on both grids) from fixed Random goal at λ = 1/2 (7/0/9 in [the fixed-share study](../docs/ARCHITECTURE.md#trajectory-utility-measures-on-shortened-hindsight-replay)). Greedy adaptive minus fixed is `not shown` on both grids (0/0/9 at equal total interactions and 1/0/9 at equal training interactions). Its advantage over the training-success rule reaches the criterion at equal training interactions (6/0/9) and the probe cost removes it (4/0/9 at equal total interactions). A primary benefit over the calibrated schedule was not shown in either group. Slurm charged 394.366111 CPU-hours including every attempt. [Results](../docs/ARCHITECTURE.md#greedy-probe-signals-for-trajectory-utility-shares) · [Plan](trajectory-utility-greedy-share/final-plan.json) · [Execution](trajectory-utility-greedy-share/README.md) |
| [`trajectory-utility-alp-ablation/`](trajectory-utility-alp-ablation/) | Does ALP in TU copies improve success, and what does ALP gain from seeing the TU goal? | Complete. Two new arms on 28 mazes, seeds 42–61, with 1,120 new-arm runs and 140 full-step pilot controls. The registered comparisons use archived full-step and S+1 results. | Without aliasing, ALP improves primary success through its amount (5/0/9 for episode-goal ALP minus values only). The TU goal contribution is inconclusive. The dose check passes throughout. Slurm charged 481.174167 CPU-hours across all attempts. [Results](../docs/ARCHITECTURE.md#alp-in-trajectory-utility-copies) · [Plan](trajectory-utility-alp-ablation/final-plan.json) · [Execution](trajectory-utility-alp-ablation/README.md) |
| [`trajectory-utility-adaptive-share/`](trajectory-utility-adaptive-share/) | Does responding to training success improve on a fixed TU share or a calibrated schedule? | Complete. Two new arms on 28 mazes, seeds 42–61, with 1,120 measured runs and 1,120 archived references. Two test caps, per-pair records and write-distance counters. | The primary adaptive − scheduled verdict is no clear effect without aliasing. With aliasing it is mixed (1/1/19, Littman57 above zero and MazeE2 below). The registered distance prediction holds on all nine mazes without aliasing. Slurm charged 534.167222 CPU-hours across all attempts. [Results](../docs/ARCHITECTURE.md#adaptive-and-scheduled-shares-for-trajectory-utility) · [Plan](trajectory-utility-adaptive-share/final-plan.json) · [Execution](trajectory-utility-adaptive-share/README.md) |
| [`trajectory-utility-goal-reach/`](trajectory-utility-goal-reach/) | How do reached and unreached TU goals affect success and the first decision when requested or realized TU shares are comparable? | Five arms on nine mazes without aliasing, seeds 42–61. 855 completed grid jobs and 45 amended-pilot runs. Both test caps, per-pair records and cumulative replay counters. | [Results](../docs/ARCHITECTURE.md#reached-and-unreached-goals-in-trajectory-utility-copies), [plan](trajectory-utility-goal-reach/amended-final-plan.json), [execution](trajectory-utility-goal-reach/README.md). All 360 control identities passed before analysis. At 100k the matched arm's far-pair advantage over reached persists with close realized shares. Slurm charged 31.218333 CPU-hours across both pilots and every attempt. Two verified raw copies and analysis outside Git. |
| [`trajectory-utility-pair-decisions/`](trajectory-utility-pair-decisions/) | Do Random goal copies improve the first decision and its value estimate on far pairs earlier than S+1? What do hindsight copies add over E+1, and how do Mean value and Random goal differ? | Post hoc analysis of stored rows, no new runs. Per-pair test records of seeds 42–46 for E+1, S+1 and both TU measures at λ = 1/4, 1/2, 3/4 and 1, on 28 mazes and every checkpoint; copy counters from seeds 42–61. 5,600 input files. | [Results](../docs/ARCHITECTURE.md#first-decisions-and-value-errors-under-trajectory-utility-copies-by-start-goal-distance), [plan](trajectory-utility-pair-decisions/plan.json) committed before any computed number, [execution](trajectory-utility-pair-decisions/README.md). Verdict cells (supported/contradicted/inconclusive): P1 5/0/3, P2 2/4/2, P3 5/1/0, P4 5/0/1, P5 2/0/2. Associations only. No CPU-hours charged. |
| [`trajectory-utility-proportions/`](trajectory-utility-proportions/) | How do fixed TU shares and goal selection affect test success, and which share carries to the adaptive study? | Complete, six new arms and three archived references on 28 mazes, seeds 42–61. 3,360 new-arm runs, 1,680 references and a secondary 100-step test. | [Registered results](../docs/ARCHITECTURE.md#fixed-trajectory-utility-shares-on-shortened-hindsight-replay), [plan](trajectory-utility-proportions/final-plan.json), [execution](trajectory-utility-proportions/README.md). Validation selects λ = 1/2 without aliasing and λ = 1/4 with aliasing. Slurm charged 1,398.989444 CPU-hours with pilot and recovery. Two verified data copies. |
| [`trajectory-utility-measures/`](trajectory-utility-measures/) | How do two trajectory utility scores compare with random goal selection and S+1 at a fixed replay share? | Complete, three TU arms and archived S+1 on 28 mazes, seeds 42–61, 1,680 TU runs and 560 references. K = 8, F = 2000. | [Registered results](../docs/ARCHITECTURE.md#trajectory-utility-measures-on-shortened-hindsight-replay), [plan](trajectory-utility-measures/plan.json), [execution](trajectory-utility-measures/README.md). Mean value carries forward. Slurm charged 817.006667 CPU-hours including pilots and recovery. Two verified data copies. |
| [`per-goal-reward-ablation/`](per-goal-reward-ablation/) | How much do separate values help ACS2, episodic replay and shortened hindsight copies across the ALCS maze set? | Complete, six arms on 28 mazes, seeds 42–61, 2,760 new runs and 600 references. Budgets 2M and 4M on Woods14. | [Registered results](../docs/ARCHITECTURE.md#per-goal-reward-ablation-on-the-full-maze-set), [plan](per-goal-reward-ablation/plan.json), [execution](per-goal-reward-ablation/README.md). Per-goal values improve all three bases on all 28 mazes in both measures. Additional replay effects and interactions depend on measure and aliasing group. Grid and pilots use 982.042222 CPU-hours. Two verified data copies. |
| [`per-goal-reward/`](per-goal-reward/) | Do separate classifier values for each goal help episodic ER and shortened HER, and does the copy benefit change? | Complete: two new arms, six mazes, seeds42--61, 240 first-attempt runs including the unchanged pilot, 1,960 rows and 417,660 pair records on seeds42--46. E/S/G/R archives preserved as references. | [Registered results](../docs/ARCHITECTURE.md#per-goal-reward-values-with-a-shared-transition-model), [plan](per-goal-reward/plan.json), [execution](per-goal-reward/README.md). 9.273333 of 29 cumulative CPU-hours, zero failures/reservations. Both arms improve over their bases on six mazes in both measures; S+1 also improves over G. Interaction: primary mixed, final copies gain less; interpret the final label with the linked post-hoc ceiling context and separate MazeMA result. Both mechanism criteria hold on Maze4--7. Two independently verified archive copies. |
| [`baseline-pilot/`](baseline-pilot/) | How do ACS2 and uniform-replay ACS2ER compare with the random-policy floor and with each other on ten sparse goal configurations at equal interactions? | Pilot seed 42, followed by seeds 42–61 for both agents: 400 selected grid runs and 3,800 rows. Five maze, three HandEye, one Taxi and one BitFlipping configuration; budgets and checkpoints below. | [Pilot grid: ACS2 and ACS2ER on ten goal configurations](../docs/ARCHITECTURE.md#pilot-grid-acs2-and-acs2er-on-ten-goal-configurations). Archived learning data came from clean measurement commit `af3ce49b2df0f5a764efb49be9c48da54ebe0040`; operations were versioned separately. |
| [`relabeling-composition/`](relabeling-composition/) | What goals, endings, fallback routes and objective-call costs does relabeling produce on random-policy history before a replay agent learns? | The same ten configurations, seeds 42–61, uniform actions, no learning. Finish the first episode meeting 20,000 steps per run: 200 runs, 4,003,305 steps, 4,800 rows and 240 strategy/rule/filter summary cells. | [Random-policy composition before replay agents](../docs/ARCHITECTURE.md#random-policy-composition-before-replay-agents), within [Trajectory storage and relabeling](../docs/ARCHITECTURE.md#trajectory-storage-and-relabeling). Initial schema-1 data: `a86b7db2d80f04a9aac0693bd871b7ca8d8f6785`; current schema-2 fix-round archive: `cd950fc805e6f99f86fbfe5dceb1e735955ec4f7`. |
| [`maze-baselines/`](maze-baselines/) | How do ACS2 and ACS2ER generalize to held-out starts for trained coordinate goals in six mazes? | Geometry-only start-goal pairs fixed by `pair-protocol.json`; schema-5 training/validation/test blocks and corrected goal-conditioned knowledge. The unchanged `maze-goals-v1` is auxiliary. A seed-42 cost pilot precedes a separately approved twenty-seed plan. | [Start-goal pair holdout](../docs/ARCHITECTURE.md#start-goal-pair-holdout). Registration commit `eef356cfe050f5e11502e7a1e9a4a229bda29de3`; diagnostics, plans, accounting and results remain outside Git. |
| [`her-variants/`](her-variants/) | How do full and values-only hindsight copy updates compare with original-only episodic replay, and does one replay update explain the ACS2ER diagnostic? | Completed validation-only tuning on seeds 42–46, five-agent grid on seeds 42–61 across six mazes and fixed-proportion controls: 820 runs and 6,680 rows. | [Hindsight copy updates and held-pair replay results](../docs/ARCHITECTURE.md#hindsight-copy-updates-and-held-pair-replay-results). Approved registration `e18aca0f…`, unchanged measurement commit `a592a5b`; 34.6125 CPU-hours including pilots. Raw checks and accounting remain outside Git. |
| [`hindsight-admissibility/`](hindsight-admissibility/) | Does removing trivial or post-goal copies improve full-update HER at fixed p=2/3? | Completed two-arm pair grid: six mazes, seeds 42–61, 240 runs and 1,960 rows; no tuning. All 98 pilot-overlapping rows reproduce bit for bit. | [Held-pair success after excluding reached goals](../docs/ARCHITECTURE.md#held-pair-success-after-excluding-reached-goals), [approved plan](hindsight-admissibility/plan.json), [execution and analysis](hindsight-admissibility/README.md). 10.038056 allocated CPU-hours including the pilot, within 30 approved; both copies verified. Primary shortened − episodic replay intervals are positive on all six mazes, shortened − HER on Maze4–7 and Woods14. Archived HER and pair-baseline references are reused. |
| [`hindsight-proportion/`](hindsight-proportion/) | Which requested copy proportion improves shortened full-update HER, and does its goal rule help at a similar realized dose? | Completed: 120 validation-only tuning, 120 dose-control and 120 conditional test runs, seeds 42–46 / 42–61. Selected p: 1/2 on Maze4, 4/5 on Maze5–7 and Woods14, 1/3 on MazeMA. Choosing p has no positive primary interval; the rule contrast is positive on five mazes. 17.346944 allocated CPU-hours including pilot and failures. | [Validation choices and dose control](../docs/ARCHITECTURE.md#validation-choices-for-hindsight-proportions-and-dose-control). Exact decomposition and thresholds, paired t(19) intervals, route/value/model/cost diagnostics and two verified archive copies. |
| [`replay-schedule-and-order/`](replay-schedule-and-order/) | Do fewer late replay draws or backward one-goal episode passes improve selected-proportion shortened HER, and do they help hindsight more than original-only replay? | Complete: 120 validation screening runs selected B at 30000 on Maze4 and Woods14, at 100000 on MazeMA, and base elsewhere; C selected base on all six mazes. All 120 conditional test runs completed. Schedule effects and their HER-specific interactions include zero in both registered views. | [Mechanism and pilot](../docs/ARCHITECTURE.md#replay-schedules-and-episode-pass-order), [paired results](../docs/ARCHITECTURE.md#validation-choices-and-paired-results-for-replay-schedules-and-episode-order), [approved plan](replay-schedule-and-order/plan.json). Total 21889 allocated CPU-s (6.080278 of 60 CPU-h), including both pilots and all six earlier failed attempts; zero reservations. References reused without new allocations; raw rows, exports and two verified copies remain outside Git. |
| [`per-pair-diagnostics/`](per-pair-diagnostics/) | Do greedy first decisions follow the goal, and how do their values and winning rules compare with the environment optimum? | Five unchanged presets, hindsight p=2/3, six registered mazes, seeds42--46, all blocks and checkpoints. All 150 runs completed: 1225/1225 shared rows identical, 1044150 pair records checked, 5.413889 allocated CPU-hours including the pilot. The 228 registered entries and separate post-hoc views are complete. | [Record and capped ground truth](../docs/ARCHITECTURE.md#per-pair-first-decisions-and-capped-maze-values); [goal dependence and action value errors](../docs/ARCHITECTURE.md#goal-dependence-and-action-value-errors). Shared grid identity checks every deterministic field outside pair records; raw rows, figures and Polish reports remain outside Git. |
| [`goal-rule-copies/`](goal-rule-copies/) | Do hindsight copies help when only goal-specific rules receive their reward updates? | Complete: six mazes, seeds42--61, 120 first-attempt runs and 980 rows; 208830 new-arm pair records on seeds42--46. Reward/model dose counters retained. | [Registered results](../docs/ARCHITECTURE.md#held-pair-success-with-goal-specific-copy-rewards), [approved plan](goal-rule-copies/plan.json), [execution](goal-rule-copies/README.md). 5.268333 of 15 cumulative CPU-hours including pilot, no failures or reservations. Registered outcome helps; mechanism criterion met on Maze4--6. Historical references reused, two verified archive copies. |
| [`reward-update-dose-control/`](reward-update-dose-control/) | Does choosing reward recipients explain G's gain beyond randomly skipping the same fraction of copy reward updates? | Complete: six mazes, seeds42--61, 120 first-attempt runs including the unchanged pilot, 980 rows and 208830 pair records on seeds42--46. | [Registered results](../docs/ARCHITECTURE.md#reward-recipient-choice-at-a-calibrated-skip-dose), [plan](reward-update-dose-control/plan.json), [execution](reward-update-dose-control/README.md). 4.846667 of 14 cumulative CPU-hours, zero failures/reservations. Outcome: rule choice beyond fewer updates (A+=5, A-=0, B+=3). Dose checks pass all six; joint mechanism criterion holds only on Maze5 and is not met. |
| [`grid/`](grid/) | How can later goal experiments reuse one execution path? | Manifest-driven submission, node guards, row adapters, attempt selection and allocation accounting. | One reusable copy of the original pilot tools; no lease, host pinning or laptop dependency. |
| [`value-consistency/`](value-consistency/) | Does consistency prioritization improve hindsight replay beyond an unprioritized independent-head ensemble at equal interactions and draws? | Completed four-arm K=2/4 grid: fixed T=24, query-free T=0 controls, six mazes, seeds 42–61, 480 selected runs and 3,920 rows; no tuning. Full/future/every-transition copies at p=2/3. | [Results and provenance](../docs/ARCHITECTURE.md#held-pair-success-with-fixed-temperature-consistency-selection), [approved registration](value-consistency/plan-draft.json), [execution and analysis](value-consistency/README.md). 53.845 allocated CPU-hours including every pilot and failed attempt, within 110 approved; all 180 pilot identity rows pass, both raw copies verified. Primary VCP − control intervals are below zero on five mazes at K=2 and four at K=4; the others include zero. Verified HER and pair-baseline references are reused. |

Shared scoped submission and resumption require the resolved batch root to belong to
the checksum-verified accounting scope before any budget or scheduler call. VCP
verification also requires exactly one admission per declared cluster root and ties
the approved recovery to the second Maze4/K=2 ledger entry. A read-only allocation
inventory on 2026-10-17 matched all 1655 `tu-` allocations since 2026-10-10 to exactly
one archived ledger entry, with none unmapped. It reproduces 124605 CPU-seconds for
the hindsight study and 193842 for VCP; twenty VCP pilot tasks cancelled before
allocation have archived zero-CPU accounting records. These checks support the
reported allocation totals without changing archived studies or their operations.

## Baseline pilot

Under the supervisor's train/validation/test goal protocol, the maze results are a
pilot rather than the final thesis comparison. HandEye, Taxi and BitFlipping results
describe limitations outside the main discrete multi-goal maze comparison. The grid
preserves the registered thesis preset, goal pools and equal budgets for both agents.

| Configuration IDs | Goal pool | Episode cap | Maximum interactions per agent/seed |
|---|---|---:|---:|
| `maze4_c5_full`, `maze4_c5_p4` | Full / four registered cells | 5 | 10,000,000 |
| `maze6_c10_full`, `maze6_c10_p4` | Full / four registered cells | 10 | 10,000,000 |
| `maze7_c10_full` | Full | 10 | 10,000,000 |
| `handeye4_c50_full`, `handeye4_c50_p4` | Full / four registered block positions | 50 | 10,000,000 |
| `handeye5_c50_full` | Full | 50 | 2,000,000 |
| `taxi_c200_full` | All four delivery goals | 200 | 10,000,000 |
| `bitflip8_c8_full` | All binary eight-bit goals | 8 | 1,000,000 |

Checkpoints are 1k, 3k, 10k, 30k, 100k, 300k, 1M, 2M, 5M and 10M, truncated
at each configuration's budget. Evaluation occurs at the first completed episode
meeting a checkpoint; rows preserve nominal and actual interactions. The primary
score is the equally weighted mean checkpoint success within each seed, then the
mean and SE across seeds; paired agent differences use the registered t(19) analysis.

[`baseline-pilot/pilot.json`](baseline-pilot/pilot.json) is immutable (SHA-256
`8b0a4badd4b2e65025e0e37536e5f45b1323abfb8fe83aab7a43ae9dbae4e77e`).
The approved grid plan, retained beside the archived raw data, has SHA-256
`862f77785f1cf73fc58e81a88fabeac4b708ee908082f227a499d5cb2e4efb98`.
The registered restricted-pool salt `acs2-tu-phase3b-pool-v1` keeps its historical
label because changing its bytes changes the selected pools. Registered values,
row formats, field names and schema contracts are not renamed with directories.

For archived analysis, set `GRID` to the archived grid root (currently
`~/Desktop/tu-runs/3b/grid-v1/`) and `PILOT` to the pilot batch root (currently
`~/Desktop/tu-runs/3b/20260930-pilot-v1/`). From the repository root, for each
configuration ID in the table:

```bash
python3 -B experiments/baseline-pilot/analyze_grid.py \
    --root "$GRID" --pilot "$PILOT" --configuration maze4_c5_full
python3 -B -m unittest discover -s experiments/baseline-pilot -p 'test_*.py'
```

The analyzer validates registered assignments, complete attempts, raw checksums,
references and seed-42 agreement with the pilot. It writes beneath the supplied grid
root's `analysis` directory, outside a checkout. Use an independent copy of the grid
root when comparing reproductions; it requires `approved-plan.json`, `ledger.json`,
`batches/` and `attempts/`, with the attempt directories inside that copied root.
[`baseline-pilot/README.md`](baseline-pilot/README.md) documents pinned binary builds,
pilot submission, approved grid execution, accounting and recovery. Re-running the
learning grid is a new experiment scope and requires authorization; reproducing its
analysis does not.

The pilot tooling is preserved as the record of how this grid ran. Its reusable copy
now lives in `grid/`; later experiments add registrations and analyses without
changing this archived directory.

Current hindsight run names are `acs2her`, `acs2her_values`,
`acs2her_values_shortened`, `acs2her_nontrivial` and `acs2her_shortened`;
their episodic ACS2ER control is `acs2er_episodic`,
and the one-update ACS2ER variant is `acs2er_one_update`. The closed `her-variants/`
registration, analysis and rows retain their old names and pinned binaries. Shared
grid readers use [one mapping](grid/agent_names.json) when comparing new rows with
that archive; the [dated architecture table](../docs/ARCHITECTURE.md#agent-run-names-2026-10-14)
records the names and defining modules.

## Relabeling composition

The probe measures final, future, episode and uniform-real goal strategies, three
admissibility rules and both candidate-filter settings. Relabel request proportion is
one, with original-goal fallback for an empty admissible distribution. Episode results
are step-weighted, then per-seed quantities are averaged equally. Route-conditional
shares and scoring/selection/provenance costs are reported separately. It uses the
same tasks, caps, goal pools, preset identity and random streams as the registered grid.

Set `COMPOSITION_RAW` to the archived fix-round `composition-raw.jsonl` under
`~/Desktop/tu-runs/4/` and `COMPOSITION_OUT` to a new directory outside every Git
checkout. Reproduce all three summary files without collecting new interactions:

```bash
python3 -B experiments/relabeling-composition/summarize.py \
    "$COMPOSITION_RAW" --out "$COMPOSITION_OUT"
python3 -B -m unittest discover -s experiments/relabeling-composition -p 'test_*.py'
```

The archived fix-round raw file has SHA-256
`61f1e416ae3bc4e78e27899ec30a2d28348230921010b28ae6bfc112d639951d`.
The summary validates schema 2, complete seed/configuration sets, route identities and
objective-call totals, producing `summary.json`, `summary.csv` and
`composition-report.md`. Schema-1 data remains archived and is not accepted by this
summary version. Output wording and data field names remain part of the preserved
analysis output, including historical labels in generated reports.

For a separately authorized new collection, the measurement example is
[`acs2-measure/examples/trajectory_composition.rs`](../acs2-measure/examples/trajectory_composition.rs):

```bash
cargo run --release -p acs2-measure --example trajectory_composition -- --out "$COMPOSITION_RAW"
```

Build provenance records the commit used, so a new run names its own source rather than
the archived data's commit. The full storage/relabeling semantics, exact composition,
limitations and acceptance evidence are in the linked architecture sections.
