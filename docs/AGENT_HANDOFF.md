# Agent onboarding — ACS2 Rust, multiplexer scaling and experience replay

Handoff for a fresh session. `CLAUDE.md` at the repo root carries the operational rules
and loads automatically — read it, then this. `docs/PROJECT_CONTEXT.md` says what the
project is, `docs/ARCHITECTURE.md` how it is built, `reports/MPX_final.md` is the
scientific narrative, `reports/MPX<k>_runs.md` every run at a size in one table. This
file carries only the **live state**.

**The 264-bit chain of §8 step 3 was stopped on 2026-12-29** at 105,245,000 trials with
knowledge 0. `mpx_census` learns identically, replayed all of its trials in under five hours
(§6, "The chain was replayed from zero") and carried the same run on to 293.5 M trials, still
without a start. Plan k=264 work with that program; the time and cost estimates in §5, §6 and
§8 describe the old one.

**k=264 is no longer only this chain.** `experiments/multiplexer-attribute-weights` weights the
attribute draws of ACS2 by pair statistics from its own trials: under `flip` it reached sampled
knowledge 1 on 30 of 30 seeds at k=264 (median 1.95 M trials) and on all ten seeds run at each
of 521 and 1034. Plain ACS2 in the same program does start at k=264 under `outcome` with a
looser `u_max`: three of four runs at 13 and 14 held knowledge above 0.01 from 46-56 M trials
on, one reached accuracy 0.99 at 284.9 M, none reached knowledge 1. Under `flip` four runs had
not started within 300 M. Numbers and limits: `docs/ARCHITECTURE.md`, "Attribute weights in
multiplexer learning".

**Branch: `feature/mpx264`**, cut from `main` on 2026-09-11 — checkpointing is merged and
`main` is level with it. `feature/checkpointing`, `feature/mpx`, `feature/mpx264` (the
earlier one), `feature/acs2er`, `feature/cpuSingleComp` and `develop` were all merged and
deleted. The cluster clone `~/acs2-rust-repo` tracks `feature/mpx264` too.

**Git history was rewritten on 2026-09-09** to drop agent co-author trailers; every commit
is authored solely by the user, and GitHub lists one contributor. Check before any merge
to `main`, because repairing it later means another force-push:

```
git log --oneline --grep="Co-Authored-By" --all | wc -l     # must be 0
```

**The repository is public and shared with the supervisor's other students** — he asked
for it as a base for their work and the user agreed (correspondence 28/29). That raises
the bar on README and `reports/MPX_final.md`, both written for that audience, and it is
why one-off working reports are not committed, and why the user's private working log
lives outside the checkout rather than in it.

## 1. Where the research stands

**MPX-70 is solved** at knowledge = 1.0 on all five seeds tried (17.8 M–66.4 M
trials, 268–277 reliable rules at the ideal specificity 7). Published ACS/ACS2
results stop at 20–37 bits.

**MPX-135 is solved.** Two results, and the distinction between them is the whole
story:

- **Task performance and anticipatory knowledge differ.** The canonical seed-42
  `u_max=11` accuracy log contains 2,715 points over 325.8 M trials, beginning at
  0.4989. Only 769 points (28.3%) print 1.0000; the last lower reading is at
  299,160,000 trials. Later readings print 1.0000 while knowledge is near 0.7499.
  This is rounded sampled accuracy: 49,999/50,000 also prints 1.0000, so it does
  not establish exact zero error.
- **Under `--encoding outcome`, four of five seeds reached sampled knowledge 1.0:**
  s42 at 43.2 M, s43 at 46.8 M, s45 at **55,560,000**, and s46 at 30.2 M trials,
  with 539 / 539 / 532 / 535 reliable rules at specificity 8.00–8.01. Seed 44 was
  cancelled before success. Its earlier bloated population is not evidence that
  it could never converge.

At canonical encoding and epsilon 0.8, four time-limited runs ended at last sampled
knowledge 0.7499 (s42) and 0.4980 / 0.4980 / 0.4918 (s43–45). These are finite-run
readings, not ceilings. The class-level diagnosis is in §3.

**`epsilon = 1` reaches sampled knowledge 1.0 at k=135 under canonical encoding, on two
seeds.** Seed 43 at **427,920,000** trials (152.3 h) and seed 44 at **152,280,000** trials
(66.3 h, 529 reliable at specificity 8.05). Seed 42 was attempted twice and closed neither
time.

**The strongest evidence for the claim is within seed 44, because it controls for the seed.**
Same encoding, same `u_max=11`, only `epsilon` differs:

| epsilon | verdict | trials | knowledge | reliable |
|---|---|---|---|---|
| 0.8 | TIME-LIMITED | 256,199,500 | 0.4980 | 260 |
| 1 | **SUCCESS** | **152,280,000** | **1.0000** | 529 |

Fewer trials and a complete result. Every earlier comparison of the two epsilons crossed
seeds, where the 3.73x variance leaves room to argue.

**Cost varies more than threefold and the inter-class gap is where it lives.** The two
wrong-answer classes open far apart, and how far is the whole spread:

| seed | first opens | second opens | gap | verdict |
|---|---|---|---|---|
| 43 | 20.2 M | 404.5 M | 384.3 M | SUCCESS at 427.9 M |
| 44 | 55.1 M | 120.4 M | **65.3 M** | SUCCESS at 152.3 M |
| 42 | 104.4 M | not by 518.6 M | >414 M | node fault, three of four closed |

A run's position partway through says nothing about its total, which §7 already says about
k=70 and now holds here too.
Seed 43 reached it at **427,920,000 trials**, with 532 reliable rules at specificity
8.02 and all four sampled coverage classes at 1.0000, in 152.3 h. This result rests
on one seed in the committed archive. Seed 42's first run hit its wall-clock cap at
301.4 M trials; the longer rerun is listed in the dated queue snapshot (§6).

**The mechanism, measured on both seeds — one class opens early, the other waits.**
Under `epsilon = 1` both seeds fill one wrong-answer class while the other stays
without reliable coverage for hundreds of millions of trials. Only seed 43 is observed
to open the second class and close within ~23 M further trials:

| seed | first class opens | second class opens | verdict |
|---|---|---|---|
| 43 | `a0_nochange` at 20.2 M | `a1_nochange` at **404.5 M** | SUCCESS at 427.9 M |
| 42 | `a1_nochange` at 80.6 M | `a0_nochange` still 0 at 301.4 M | cut by the wall limit |

Seed 42 is **not** a seed that fails to respond — it was stopped 100 M trials before the
point where seed 43's second class opened. A run sitting at 0.7442 with one class at
exactly zero is mid-climb, not converged. Re-running seed 42 with a cap past ~430 M
trials is the highest-probability route to a second full closure, well above a fresh
seed of unknown cost.

**ACS2ER exists and is validated** differentially against pyalcs (`p11_acs2er`).
First comparisons say uniform replay trades compute for episodes rather than
improving efficiency; at matched learning applications no advantage is measurable.

## 2. Hard invariants (do not violate)

- Maze path untouched: `u_max = 100000` on the maze config keeps the ALP-gen branch
  dead. Before any core change lands: `cargo test --workspace --release` green
  (**101 tests**, including reach regressions) and the P9 maze learning columns byte-identical to
  `reports/bench_rust.csv`.
- Determinism from an injected RNG, verified on 64-bit Apple M1 and x86_64 Bem2.
  No equivalence is claimed across 32-bit and 64-bit pointer widths. **Trials-to-success
  is the machine-independent metric**; wall-clock is machine-specific colour.
- Every diagnostic is read-only over the population and off by default. Learning
  is identical at equal trial counts: with and without instrumentation, seed 42
  solves k=70 at 17,880,000 trials. Evaluation overhead can change the trial count
  reached before a wall-clock cap.
- Knowledge is exhaustive for k ≤ 20 and **sampled** (50,000 inputs, fixed eval seed)
  for k ≥ 37 — state this caveat in reports.
- The user's laptop overheats; anything longer than a few minutes runs on WCSS.
- Supervisor emails: Polish, plain language, no AI jargon, **the user sends them**.

## 3. The k=135 diagnosis, in the order it was established

1. Population specificity sits at the ideal (~8.0), so "specialization outruns
   generalization" does **not** explain it. Mark density does not either — the
   solvable k=70 run ends at 0.914 against k=135's 0.935.
2. Splitting knowledge by action × correctness: the **wrong-answer** classes starve.
   Seed 42 at `u_max` = 11 filled one of the two (hence 3/4); seeds 43, 44 and 45
   have **both** at exactly zero (heading for 1/2). It is not tied to an action
   index, so swapping action labels would test nothing.
3. Scanning all classifiers at `u_max=11` contradicts the former discovery-failure
   claim. Of **4,865** qdetail points, `a0nc_any` is zero at **16**, partial at
   **2,600**, and prints **1.0000 at 2,249**. Candidate rules often cover the
   sampled class, but their best recorded quality never exceeds **0.823**, below
   `theta_r=0.9`. The deficit is reliable coverage, not absence of candidates.
   These aggregates do not identify whether candidates persist, receive conflicting
   updates, generalize incorrectly, or disappear before becoming reliable.
4. **Confirmed at k=70.** The hypothesis was that under the canonical encoding a
   wrong answer leaves the perception unchanged, so its rule must anticipate
   identity — every classifier's default effect, which has to be *narrowed*, whereas
   correct-answer rules are built directly by ALP's unexpected case. Running k=70
   under `--encoding outcome`, where both answers change the perception, **removes
   the starvation entirely and solves the problem 3.8x faster**: 4,680,000 trials
   against 17,880,000, at the same final structure (276 vs 277 reliable rules, spec
   7.01 vs 7.04). Under the canonical encoding `a1_wrong` sits at exactly 0.0000
   from 120 k to 5.88 M trials; under `outcome` all four classes climb together from
   the start. The starved class is an **artifact of the encoding**, not a limit of
   the learning mechanism. Results under `outcome` are **not comparable to the
   multiplexer literature** — it is a different problem.
5. Under `outcome`, k=135 reaches sampled knowledge 1.0 on four seeds (42, 43,
   45, 46), in 30.2–55.6 M trials; seed 44 was cancelled. At k=70 the cost is
   mixed: seed 43 goes from 17.8 M to 62.3 M. Encoding changes the cost distribution;
   canonical epsilon-1 success shows it is not required for k=135 closure.
6. `epsilon=1` removes the greedy preference for change-anticipating rules and
   reaches knowledge 1.0 on seed 43 at 427.92 M trials. Seed 42 also fills one
   previously starved class, but stops at 301.4 M, before the comparable second
   class opens on seed 43. This supports an exploration dependence; it does not
   show a seed-specific inability to respond or guarantee eventual success.

The historical diagnostic `correct` counts standard complete-address rules only.
It is kept unchanged for archive comparability. Correct specificity-`a+1` rules
can omit an address bit when both possible selected data bits agree (MPX-6:
address `0#`, data `00##`, answer 0). Zero `correct` or `addr_full` does not prove
that no correct candidate exists.

## 4. Instrumentation available (all off by default)

| Flag | Emits | Answers |
|---|---|---|
| `--log-trajectory` | `traj:` | the S-curve: knowledge, reliable count, specificity, population |
| `--log-diagnostics` | `diag:` | population-wide specificity, quality spread, mark density, experience, address-bit enrichment against a blind-choice baseline |
| `--log-coverage` | `cover:` | knowledge split into four action × correctness classes, plus matched-but-mispredicted |
| `--log-quadrant-detail` | `qdetail:` | per class, the share covered by **any** classifier and the best quality among them — separates "never created" from "never reliable" |
| `--log-accuracy` | `acc:` | how often greedy choice answers correctly — the metric the literature reports |

Experiment knobs: `--u-max derived|<int>`, `--alp-gen-variant pyalcs|butz`,
`--agent acs2|acs2er`, `--er-{buffer-size,min-samples,samples-number}`,
`--encoding flip|outcome`, `--epsilon <f64>`, `--eval-interval`,
`--rss-cap-gb <f64>`, `--checkpoint-path <p>` / `--checkpoint-every <n>`.

### The archive — where results live, and what makes a row reproducible

`reports/mpx_{verdicts,trajectory,diagnostics}.csv` is the machine-readable archive
(79 verdict rows, 68,340 trajectory points after the 2026-09-09 archive sync), rebuilt by
`tools/parse_mpx_logs.py`. `reports/MPX{70,135,264}_runs.md` is the same data rendered
to be read, by `tools/summarize_mpx.py --size <k>` — grouped by arm, in-flight runs
included, coverage classes beside knowledge.

Rebuild after pulling from the cluster; `tools/README.md` carries the exact commands.

Three traps the archive now guards, all of which had already cost something:

- **A log did not record its encoding.** Two runs differing only in `--encoding` were
  indistinguishable. Fixed: the header records `encoding` and `eval_interval`, and the
  SLURM wrapper prepends commit, job id, tag and argv. For older logs the value is
  reconstructed and `encoding_source` says how — only `header` is a record, everything
  else is inference. It caught `probe264`, which every filename rule would have
  mislabelled `flip`.
- **`peak_rss_gb = 0` on a cluster log means unmeasured**, not zero — the `ru_maxrss`
  bug, fixed in `f93b71e`.
- **Plots spliced arms.** `plot_mpx.py` grouped by seed alone; at k=135 seed 42 spans
  fourteen arms, so a "seed 42" curve was several unrelated runs concatenated. It now
  takes encoding, epsilon, `u_max`, agent, GA and replay filters, and refuses both
  mixed arms and independent runs sharing a seed. Use `--source` and `--block`.

`epsilon` is backfilled to 0.8 where absent, and that one is safe: the flag and the
header field landed in the same commit (`0bc6bd0`), so those runs had no other
reachable value.

**`--rss-cap-gb` matters more than it looks** (`bd88cc2`). The RSS ceiling used to be a
compile-time 5.6 GB constant. It never fired on the cluster while `ru_maxrss` was
misread, so it was invisible; now that `f93b71e` reads it correctly the cap is live and
would abort a k=264 run long before its memory curve is measurable. The default is
still 5.6 GB. New `--isolate-repeats` gives each repeat a fresh process and RSS peak;
`--strict-resource-limits` checks again after evaluation. Both default off for legacy
compatibility. Raise the cap explicitly for
anything at 264 bits.

**`accuracy` vs `knowledge` matters for reporting.** Knowledge demands anticipating
every transition, including the null ones a wrong answer produces; choosing correctly
needs only the change-anticipating side. The literature (ExSTraCS accuracy, ACS2ER
reward) scores task performance, so knowledge is a strictly harder criterion and the
numbers are not comparable without accuracy alongside.

## 5. Cluster

`ssh -i ~/.ssh/id_rsa_wcss alelys2099@ui.wcss.pl`, SLURM, partitions
`bem2-cpu-short` (3 d) / `bem2-cpu-normal` (21 d), MaxJobs 150. **Build
`--target x86_64-unknown-linux-musl`** — the login node's glibc is newer than the
compute nodes'. Run from the git clone `~/acs2-rust-repo`.

Submit: `sbatch [--mem=32G] --export=ALL,TAG=<tag>,U_MAX=..,AGENT=..,ENCODING=..,EPSILON=..,EVAL_INTERVAL=.. slurm/mpx_reach.sh <size> <seed> <time_cap_secs> [extra flags]`

Status: `./slurm/mpx_status.sh`. Output lands in `~/mpx_runs/`, a link into the project
directory on Lustre, **outside** the checkout — writing into the tracked `reports/` made
every `git pull` collide with a running job.

### Disk — the chain writes to Lustre, because home can fill without us

| where | limits | read it with | holds |
|---|---|---|---|
| home, `hnud:/users`, NFSv3, one 16 TB volume for all WCSS users | **51,200 MB hard per user**; **16,384 G hard for the whole `esci-users` group**, 16,281 G of it used on 2026-12-02 | `quota -s` and `quota -s -g`; `df -h ~` | both lines' clones and toolchains, `~/mpx_runs.home` until the step below |
| `/lustre/pd03/hpc-alelys2099-1784823245` (`pd01`, `pd02` link to `pd03`) | the grant's 200 GB: project 755, 180 G soft / 200 G hard, 943k / 1,049k files | `lfs quota -h -p 755 /lustre/pd03` | `mpx_runs` and `tu_runs`, each linked from home |

**Home refused writes on 2026-12-02 at 15:27** and the trajectory-utility grid failed with
`Errno 122 Disk quota exceeded`. The account held 36.3 GiB right after the failure (the
other line's reading), under its 50 GiB, so the user quota does not explain it. The limit that does is the `esci-users`
group quota: every WCSS user in that group shares it, it is the size of the volume, and at
21:39 it had 103 G left (`df -h ~` showed 104 G free, 100%). That is an inference from the
numbers, not a record of what refused the write. Either way the cause can lie outside both
lines, and it can recur.

The k264 segment running then (5872874) lost nothing. Checked the same evening:

- the evaluation grid is continuous from 62,320,000 to 80,675,000 trials at 5,000 (3,672
  points), and the accuracy grid at 100,000 (183 points);
- no segment log contains a NUL byte;
- both checkpoint generations pass their SHA-256: 80,518,000 trials, saved 17:20, and
  80,618,000, saved 19:43;
- no staging file was left behind.

A refused save cannot leave a short checkpoint: `checkpoint::write` panics on a failed
write, flush or `sync_all`, before anything is renamed. The process dies instead,
`afterany` releases the next segment, and that one fails as soon as a write is refused.
**The pending segments can drain in minutes.** This has not been observed; it follows
from the code. If a k264 segment ends early, read the quotas above before anything else,
then resubmit the rest of the chain with the same `TAG` so it resumes from the same
checkpoint.

**`~/mpx_runs` moved to Lustre on 2026-12-02 at 21:41, and `~/mpx_runs` is now a link to
`/lustre/pd03/hpc-alelys2099-1784823245/mpx_runs`.** The move was timed between two saves:
it was guarded on the predicted next save, on an unchanged primary and on no staging file,
and 153 files were compared by SHA-256 before the swap. Nothing in the chain had to
change. The pending segments' `StdOut=/home/alelys2099/mpx_runs/slurm-<id>.wrapper` and the
`$HOME/mpx_runs` that the stored script copy derives both resolve through the link. Lustre
was confirmed mounted and writable on r22c01b01, the running segment's node, with
`srun --jobid=5872874 --overlap`. Other Bem2 nodes were not checked one by one. If a later
segment fails within seconds of starting, check `/lustre/pd03` on its node first. The first
save after the move landed on Lustre at 22:07:47: 80,718,000 trials, SHA-256 verified, the
copied 19:43 generation rotated to `.prev`, and the home copy untouched.

To run a command inside the running job, pass `srun ... < /dev/null` when the command comes
from `ssh ... 'bash -s' < script`. Otherwise `srun` forwards stdin to its task and swallows
the rest of the script without an error.

The running segment's own log could not move with the rest. Its stdout is an open
descriptor on the home inode, so it stays at
`~/mpx_runs.home/slurm_mpx264_s42_k264_seg5872874.out`, and the Lustre directory holds a
link to it. On the compute node `/proc/<pid>/fd/1` still names the old path, because that is
the node's cached name for the file. Do not read it as a lost log. The inode is the one now
at `~/mpx_runs.home` (1887183840, the same size from both sides). At 22:09 the evaluation
grid was continuous through 80,715,000 trials (3,680 points), the accuracy grid through
80,700,000, with no NUL bytes. This file stays on the shared home volume until the segment
ends, so it carries the old risk for that last day. `tools/sync_runs.sh` skips that link: rsync copies it as a link, and `[ -f ]`
refuses a dangling one. The archive therefore stops at 80,680,000 trials for that segment
until the step below.

**Done 2026-12-12.** 5872874 ended at 2026-12-03 21:41 on its time cap, TIME-LIMITED at
81,695,500 trials. 5872875 started 2026-12-04 11:10 on r22c01b01 and resumed from that
count, with its log on Lustre. The link was replaced by a `cmp`-verified copy of the
finished log, and the archive now holds both segments. **Still pending, needs the user's
yes:** `rm -r ~/mpx_runs.home`. Everything in it was verified identical at the move and has
been stale since, and its checkpoints are older generations that must never be resumed
from. On 2026-12-12 `quota -s -g` showed the `esci-users` group at its limit
(`16384G*`), so home was refusing writes again while the chain wrote to Lustre.

The MPX footprint is small: `mpx_runs` is 488 MB, most of it the two checkpoint
generations. A checkpoint is ~1.8 kB per classifier on disk at 80.6 M trials, so at the
13 GB RSS cap (~750,000 classifiers) the pair is ~2.7 GB. The Lustre project quota is
shared with the other line's runs, so the cascade above applies there too if that quota
fills.

### Budget — read this before submitting anything

Grant: **20,000 CPU-hours** since the second increase landed on 2026-11-24 (5,000
originally, 15,000 from 2026-09-11, 20,000 from 2026-11-24 — QOS `GrpTRESMins
cpu=1200000`), 2026-07-23 to 2027-07-24, 200 GB of project disk on Lustre, which
holds `~/mpx_runs` since 2026-12-02 (see Disk above).
**The account also caps 500 submitted and 250 running jobs, and both lines share them**,
so a chain of long segments has to leave room for a line submitting in waves.

**Measured 2026-09-09: 4457 h consumed, 543 h left, 476 h of it already committed to
running jobs — roughly 67 h genuinely free.** A new grant application is being filed;
until it lands, submit nothing that is not already planned. The authoritative reading is

```
sshare -U -u alelys2099 -o RawUsage -n     # CPU-seconds; /3600 for hours
```

which is the **undecayed lifetime total** here — the QOS carries `NoDecay`, confirmed by
`scontrol show config` (`PriorityDecayHalfLife = 00:00:00`). Confirm that before trusting
the number again.

`sacct` **does** work, contrary to what this file said before. It rejects wide date
ranges with `Too wide of a date range in query`; query a month at a time. Retention
starts **2026-08-18**, so it cannot see the earliest runs — summing `CPUTimeRAW` from
that date gives 4264 h, which corroborates the 4367 h lifetime figure.

Two consequences that bite:

- **Burn rate is the whole story.** Jobs are 1 CPU each, so ten concurrent jobs spend
  10 CPU-hours per wall-clock hour. 633 h remaining is **under three days** at that rate,
  not months.
- **The queue was over budget on 2026-09-08.** Summing `squeue`'s `TIME_LEFT` on
  2026-09-08 gives **732 h of remaining commitment against 633 h left.** This prompted
  the cancellations below; use the 2026-09-09 snapshot above for the later balance.

Check both before a batch:

```
sshare -U -u alelys2099 -o RawUsage -n
squeue -u alelys2099 -h -o "%i|%j|%t|%L|%C"
```

**Resolved on 2026-09-08.** Four jobs were cancelled with the user's approval —
`encU9_s43` (pending), `enc135_s44`, `acc135u11`, `acc135u12` — freeing 341 h.
Immediately after those cancellations, commitment was **390 h against 630 h**,
leaving ~240 h. This is a historical snapshot, superseded by the dated reading above. Their final readings are preserved in §6; the logs are archived
on the cluster as `*.cancelled`, which the status script deliberately hides.

### Limits — read them from SLURM, not from the documentation

The user could not find these documented anywhere. They are not; SLURM is the source.

```
sinfo -o "%20P %10l"                       # TIMELIMIT per partition
scontrol show partition bem2-cpu-normal    # MaxTime=21-00:00:00
sacctmgr -n -P show qos name=hpc-alelys2099-1784823245 \
  format=Name,GrpTRESMins,GrpTRESRunMins,MaxWall,Flags
```

- `bem2-cpu-short` 3 d, **`bem2-cpu-normal` 21 d**, `bem2-cpu-interactive` 6 h.
- The grant **is SLURM-enforced**: `GrpTRESMins=cpu=900000` (was 300000) with flags
  `DenyOnLimit,NoDecay`. `NoDecay` is why `RawUsage` is the lifetime total.
  `DenyOnLimit` means exhaustion makes **`sbatch` reject new jobs**; running jobs are
  not killed, because `GrpTRESRunMins` is unset.
- **`slurm/mpx_reach.sh` self-limits to 7.5 days** (`#SBATCH --time=7-12:00:00`, plus
  the 600,000 s internal cap = 6.94 d). The "167 h per long run" figure is our own
  choice, not a cluster constraint — the queue allows **504 h per job**. Three times
  the trials in one job, no checkpointing needed, at three times the budget per job.
- **Lem is available to us and is far larger**: `lem-cpu-normal` has 17,920 CPUs
  against Bem2's 2,304, same 21-day limit. Never used. A one-hour benchmark would say
  whether its cores are faster, and nothing has run one.
  **Which partition starts sooner is not a fixed fact — probe it.** An earlier
  `--test-only` put Lem six days out and Bem2 next day, and this file recorded that as
  Lem being the contended one. Re-probed 2026-09-28: **Lem in 11 hours, Bem2 in four
  days**, the other way round. Two `--test-only` calls cost nothing and the answer moves:

  ```
  sbatch --test-only --partition=lem-cpu-normal  --time=02:00:00 --mem=4G --wrap=true
  sbatch --test-only --partition=bem2-cpu-normal --time=02:00:00 --mem=4G --wrap=true
  ```

  Bem2 reporting idle nodes does not mean a job starts on them now: `idle~` is power-save
  and the backfill estimate accounts for higher-priority pending work.

### Checkpointing carried a real result through an interruption (2026-09-27)

`eps1_s44` is the first production run to be interrupted and still reach SUCCESS. It was
cancelled deliberately at 43.8 M trials to move it off a contended node, resumed from its
checkpoint with `since_eval=0`, and solved at **152,280,000** trials. Two job logs, one
archive row (`135_s44_eps1_s44`), one SUCCESS. Everything the feature was built for, on a
result that counts rather than a smoke test.

It also settles the decision it was submitted under. This file argued in §7 that re-running
seed 42 beat a fresh seed, withdrew that after seed 42 reached 518.6 M without closing, and
the fresh seed then closed at 152.3 M — cheaper than seed 43's 427.9 M and cheaper than
either seed 42 attempt.

### A new field in `Configuration` would kill the k=264 chain (2026-09-25)

`checkpoint_identity` embeds `format!("{config:?}")` — the whole `Configuration` — and a
resume does `assert_eq!` on it. That was deliberate: nothing on the command line reaches
`beta` or `theta_r`, so a hand-listed subset would let a later executable change one and
still satisfy the gate. The cost is that **adding any field to `Configuration` changes the
identity of every existing checkpoint**, and the nine pending k=264 segments each resume
from one.

**The chain was stopped on 2026-12-29 (§6), so no pending segment can be hit by a rebuild any
more.** The identity still binds the saved k=264 states: `mpx_census` resumes from them and
asserts on it.

The chain's identity, for comparison before any rebuild:

```
size=264 seed=42 agent=acs2 encoding=outcome eval_sample=50000/1836087345
config=Configuration{number_of_possible_actions:2,beta:0.05,gamma:0.95,theta_i:0.1,
theta_r:0.9,theta_exp:20,theta_as:20,theta_ga:100,mu:0.3,chi:0.8,u_max:12,epsilon:0.8,
initial_q:0.5,initial_r:0.5,initial_ir:0.0,do_ga:true,do_pee:false,
do_action_planning:false,do_subsumption:true,alp_gen_variant:Pyalcs}
```

**So: do not rebuild the cluster binary while the chain has pending segments**, unless the
identity is verified unchanged first. **A reference copy is pinned** at
`~/mpx_bin/mpx_reach_9c737da` on the cluster — the exact executable the chain's segments
`exec` — so an accidental rebuild is recoverable by copying it back over
`target/x86_64-unknown-linux-musl/release/mpx_reach`. `tools/sync_runs.sh` now refuses to
run on any branch but `feature/mpx264`, so the archive cannot be committed onto another
line's branch by accident. A pending segment `exec`s whatever is in `target/`
at its own start time, so a rebuild reaches every segment that has not started yet. The
running one already exec'd and is safe.

This matters now because a second line of work (trajectory utility, `feature/trajectory-utility`)
is adding agents to this repository. The rule that keeps both alive is the one ACS2ER
already follows: **an agent's own parameters live in its own type** — `ReplayConfiguration`
is its own type, not a field of `Configuration` — and reaches the identity
through `AgentOptions::describe()` instead.

### Two of our own one-CPU jobs on one socket halve the big one (2026-09-25)

`k264` ran alone at **11.66 trials/s**. `eps1_s44` — a single-core k=135 job — started on the
same node and k264 dropped to **5.86**. Forty further CPUs of other users' work arriving over
the next four hours moved it only to 5.47. The drop is attributable to one core of our own,
not to the node filling up:

| on the node | k264 |
|---|---|
| k264 alone | 11.66 trials/s |
| + `eps1_s44`, 1 CPU, ours | **5.86** |
| + another user, 24 CPU | 5.76 |
| + another user, 16 CPU | 5.47 |

`ThreadsPerCore=1`, so this is not hyperthread sharing; the two jobs held CPUs 4 and 12, both
on socket 0, and the node is 2 sockets of 24. The mechanism that fits is **L3**: a k=264
population is ~870 MB and entirely DRAM-bound, while a k=135 population is ~20 MB, fits in
L3, and at 308 trials/s against k264's 5.5 it turns that cache over fast enough to evict
everything k264 has cached.

**So do not put a small-k job on the same node as a running large-k one.** Submit with
`--exclude=<node>`; `sinfo -p bem2-cpu-normal` usually shows whole idle nodes. Cost of not
doing it here: k264 at half speed for 1.6 days, and the grant paying twice for the same work.

**A running job cannot be moved.** `scontrol update jobid=N ExcNodeList=...` is refused once
the job starts, and `scontrol requeue` is refused too because jobs here are submitted with
`Requeue=0` by default. The way across is `scancel` then resubmit with the **same TAG, size
and seed**, so the derived checkpoint path is unchanged and the new job resumes where the old
one stopped — verified on 5937978 -> 5954234, which restored trials=43,800,000 with
`since_eval=0` and lost nothing. **Pass `--requeue` on submission** so that a node fault
auto-resumes instead of ending the run the way `eps135_s42b` ended.

Three things that cost days before:
- **Budget wall-clock generously.** Nodes run packed, so throughput is ~2.7x below the
  M1 and degrades within a run. A run without `CHECKPOINT=on` restarts from zero when it
  is cut off — checkpointing exists since 2026-09-10, but it is opt-in.
- **ACS2ER is memory-bound.** m = 13 at k=70 died OUT_OF_MEMORY at 8.4 GB. Give ER runs
  `--mem=32G`.
- **RSS reporting was broken until 2026-09.** `ru_maxrss` is bytes on macOS and
  kilobytes on Linux; the code assumed bytes, so cluster runs printed `0.00GB` and the
  internal RSS cap never fired. Fixed in `f93b71e`. Peak-memory figures logged before
  that commit are meaningless.

## 6. Experiments in flight

Verified live on 2026-09-11. `./slurm/mpx_status.sh`; logs in `~/mpx_runs/`. **Pull them
into the repo with `./tools/sync_runs.sh --commit`** — nothing does it automatically.

**Grant: 12,757 h of 20,000 spent on 2027-01-01.** Stopping the k=264 chain that day released
the roughly 2,400 h its remaining segments could still have used; the trajectory-utility line
also runs here.

| Job | State, 2026-09-11 | Why it matters |
|---|---|---|
| `k264` (5872532 + 5872872-80) | **stopped 2026-12-29** in segment 6 of 10 (5872876; 5872877-80 cancelled while pending), 105,245,000 trials, knowledge 0.0000, reliable 0 since 75.97 M, pop 132,889. Mean pop is 131,929 over 80-90 M and 132,518 over 90-100 M; the highest measured is 136,158 at 95.58 M. The grid is continuous at 5,000 across all six segments. The last checkpoint, 105,170,000 trials, stays in `~/mpx_runs/checkpoints/`. | **The 264-bit run of the original program.** `outcome`, `u_max=12`, `EVAL_INTERVAL=5000`, `ACCURACY_EVERY=20`, `RSS_CAP_GB=13`, `CHECKPOINT_EVERY=100000`. Every segment ran clean, each resuming from its checkpoint. `mpx_census` carried the same run on, see below. Read it by what its rules are made of, then by the population and `reliable`, not by knowledge. |

### The chain was replayed from zero with `mpx_census` (2026-12-29)

`acs2-bench/src/bin/mpx_census/` keeps rules as bit masks beside a matching index
(`experiments/multiplexer-rule-census/README.md`). Started from an empty population with the
chain's seed and options, it reached **the chain's own state, byte for byte** except
`peak_rss`, `wall` and the checksum line, at both saved points: 80,618,000 trials (131,237
rules) and 103,370,000 trials (134,506 rules). The replay took **4 h 56 min on one
`lem-cpu-normal` core**, 5,300-5,600 trials/s at 130,000 rules. The chain needed about 107
days for the same trials.

Read every 10 M trials from 10 M to 103 M, the population shows no trend that precedes
learning at k=135: address enrichment stays between 1.03 and 1.08, the correlation of quality
with true accuracy between 0.07 and 0.09, no rule is reliable at any of these points, and one
to five rules have a true accuracy of at least 0.6. Mean specificity creeps from 13.9 to
15.2. One run, one seed, not a ceiling.

**The chain was then stopped, on 2026-12-29 with the user's approval**, because the new program
repeats its work in hours. The same run went on from the state at 103,370,000 trials as the
`plain_continued` arm of `experiments/multiplexer-attribute-weights` (job 6739695,
started 2026-12-29 13:50, grid 5,000). Past the saved state the two programs still agree: at all
375 points both measured, from 103,375,000 to 105,245,000 trials, the rule counts are
identical. The job's time limit cut it on 2026-12-30 at 09:50. Its last point is at 293,505,000
trials with knowledge 0, at most 0.00011 on the way, and 144,069 rules. The program saves its
state only at the end, so the trajectory is all that is left. One seed with `u_max` 12, not a
ceiling.

`mpx_census` covers the `pyalcs` variant with the multiplexer defaults. In `resume` mode it
saves only at the end of `max_trials` and prints no `traj:` lines, so a long run goes in steps.

### Read a k=264 run by its population, not by its knowledge

All five k=135 `outcome` seeds have the same shape, and it is the reason a long stretch of
`knowledge=0.0000` says nothing:

| seed | peak population | at trials | knowledge **at the peak** | solved |
|---|---|---|---|---|
| 42 | 80,696 | 2.76 M | 0.0352 | 43.2 M |
| 43 | 75,861 | 2.40 M | 0.0158 | 46.8 M |
| 44 | 81,551 | 3.36 M | 0.0206 | cancelled mid-collapse at 4.8 M, knowledge 0.1583 and rising |
| 45 | 77,069 | 2.52 M | 0.0279 | 55.6 M |
| 46 | 82,050 | 2.76 M | 0.0375 | 30.2 M |

The population bloats, knowledge stays near zero throughout, and then the population
collapses 10-15x within about 5 M trials while knowledge climbs from ~0.03 to ~0.85. Seed
42 went 80,696 -> 6,418 between 2.76 M and 7.8 M trials, and knowledge went 0.0352 -> 0.8527
over the same stretch. Success comes later, at a population near 2,500-3,100.

**So the leading indicator is the population turning over, and it arrives long before any
knowledge signal.** At 3.815 M trials k=264 sits at 96,603 — already above every k=135
peak — with growth decelerating from +19,362 per 500 k trials early on to about +4,000 now.
That is the bloat phase behaving as it did at k=135, not a stalled run.

What this does **not** establish: that this run collapses at all, or when. It never reached a
peak. One plain k=264 run has shown the whole shape since: `outcome`, `u_max` 13, seed 42 peaked
at 221,728 rules at 42.9 M trials with knowledge 0.005, was down to 16,367 rules and knowledge
0.67 at 200 M, and ended at 9,599 rules and 0.74 at 300 M. The collapse took over 100 M trials
there, not 5 M.

**At 79.5 M trials, what has and has not happened.** The population has not collapsed; it
still creeps upward, from 120,113 averaged over 20-30 M to 130,231 over 70-80 M, peaking at
134,419 at 69.25 M. A reliable rule has existed at exactly **19 of 15,894** measured points:
one at 4.245-4.250 M, and one that held from **75.890 M to 75.970 M** — 80,000 trials, 17
consecutive points — at specificity 13 then 14, against the ~9 an ideal k=264 rule would
have. It then vanished and has not returned in the 700 points since. Knowledge has touched
**0.0001** and is otherwise 0. These are single over-specialised candidates crossing
`theta_r` and falling back, not the transition: at k=135 the solved runs went from 97 to 423
reliable rules within 1.3 M trials.

**A better-anchored estimate than the one withdrawn below.** The ratio from first reliable
rule to solution is measurable on every solved seed, and unlike the population peak, k=264's
first reliable rule *is* known (4.245 M). At k=135 that ratio is **42x to 60x** (seeds 46,
45, 43, 42), which put a k=264 solution at **178-255 M trials**. **That band was missed**: the
continued run passed 293.5 M trials without a start. It was an extrapolation from one size step.

**An estimate was made from this analogy and withdrawn.** On 2026-09-27 the population's local
maximum at 15.4 M trials was taken for the peak, and the k=135 peak-to-solve ratio of 11-22x gave
170-340 M trials. By 2026-10-10 the population had reached 122,470 at 29.8 M trials, still climbing:
**15.4 M was not a peak**. Anchoring instead on the k=70-to-k=135 peak-trial ratio of 15.3x would put
the peak near 42 M and a solve at 460-930 M, beyond what the chain can reach at 10.8 trials/s.

Both numbers rest on a peak nobody has observed, so **neither is a forecast**. What is known: the
chain's hard end is **about 2027-04-07** and its reach at current throughput is **~198 M trials**. The
thesis is due March 2027, so the thesis cannot depend on this run — which is why it is additional
research. Report the measured boundary if that is what it turns out to be. (Written for the
original program. `mpx_census` carried the run to 293.5 M trials in under a day, so the reach no
longer depends on the chain.)

### What the k=264 rules are made of, read from two checkpoints (2026-12-28)

The chain logs no diagnostics, so the population itself was read, at 80,618,000 and at
103,370,000 trials. The table was reproduced on 2026-12-28 by `mpx_census` and once more
by independent code. For a multiplexer the probability that a rule is right when it matches follows
exactly from its condition, so "true accuracy" below is computed, not sampled. Specificity
counts input attributes only; the archived `diag:` lines also count the validation attribute.

| | 80.6 M trials | 103.4 M trials |
|---|---|---|
| rules | 131,237 | 134,506 |
| specificity, mean (ideal 9, `u_max` 12) | 15.02 | 15.15, maximum 33 |
| address bits per rule, against blind choice | 0.471 against 0.455 | 0.476 against 0.459 |
| experience, mean | 2.65 | 2.64 |
| correlation of quality with true accuracy | 0.086 | 0.088 |
| rules with true accuracy of at least 0.6 | 1 | 5, best 0.75 |

- **The composition did not move over 22.8 M trials.** Attributes are chosen almost blindly.
  That is a reading of one run, not a ceiling: at k=135 under `flip` with `u_max` 10 the
  address enrichment stayed near 1 for about 100 M trials and then rose.
- **Rules are replaced before they are tested.** Experience starts at 1 for a copied rule, so
  a mean of 2.64 is 1.6 applications; 35% of the rules have had none and 61% at most one. The
  action set holds about 18-19 rules and at least four or five new ones enter per trial.
- **`u_max` does not bind children.** The `pyalcs` variant generalizes the parent and leaves
  the child with every attribute the parent had. 70% of the rules are above the limit; those
  with 14 or more attributes are 57% of the population and 4% of action-set membership.

**Address enrichment moves before the population collapses, not before knowledge.** The first
lasting knowledge (three points at or above 0.01) precedes enrichment 2 in all 40 runs at k=37
and k=70; at k=135 the two fall on the same point in three runs of four and 0.16 M trials apart
in the fourth. What moves earlier at k=135 is enrichment 1.2 (0.60-0.84 M trials) and a
correlation of quality with true accuracy of 0.2 (0.84-1.32 M). In the archived `diag:`
lines at k=135 it reaches 2 (three points in a row) at 2.0-2.9 M trials in all five `outcome`
seeds with `u_max` 11, while knowledge reaches 0.99 at 18.7-25.7 M in the four that finished.
Under `flip` the same moment depends strongly on `u_max`: 200 M trials at 10, 9-28 M at 11,
3.7-4.9 M at 12, 4.1 M at 13, 12 M at 14, 15 M at 16, and not at all within 9.5 M at 9. So
`u_max` 12 may be too tight for k=264. Later runs under `outcome` fit that: with 13 and 14 three of
four started by 56 M trials, with 12 the one seed had not by 293.5 M. Two seeds per setting
against one do not isolate `u_max` as the cause.

**Throughput is bound by moving rules, not by learning.** A k=264 rule is 7,504 bytes inline
and each removal shifts every later one. On an M1 with 40,000 such rules one removal takes
6.3 ms and one scan for matching rules 6.9 ms.

Both checkpoints are kept in `/lustre/pd03/hpc-alelys2099-1784823245/mpx_snapshots/`, outside
`~/mpx_runs` so that the sync does not pull them. They are for reading only and must never be
resumed into the chain's path.

### `eps135_s42b` was killed by the node too, at 518.64 M trials

**FAILED 2026-09-16 11:02:53 with SLURM exit `0:7` — SIGBUS**, on node `r22c01b03`, at
MaxRSS 704 MB against 8 GB, after 6 d 21 h and **165 CPU-hours with no checkpoint**. It
predates the feature. This is the **second** node fault on this project and the second on an
un-checkpointed run; `encU9_s42` went the same way. Nothing replaced it for the seven days
before the failure was noticed.

Its final reading is the substantive part: **518,640,000 trials, knowledge 0.7499, sampled
accuracy 1.0000**, 398 reliable at specificity 8.00, and three of the four coverage classes
fully closed:

| class | closed at |
|---|---|
| `a1_nochange` | 104.40 M |
| `a1_change` | 127.08 M |
| `a0_change` | **443.76 M** |
| `a0_nochange` | **still exactly 0.0000 at 518.64 M** |

`a0_change` closing at 443.76 M says the run was still making structural progress late. What
it did not do is open its second wrong-answer class. Seed 43's two wrong-answer classes
opened 384.3 M trials apart (20.2 M and 404.5 M); seed 42 is now **414 M apart and open**,
having passed seed 43's gap by 30 M trials without closing.

**That is not a ceiling and must not be written as one.** It is one seed against one seed,
and the measured seed variance at k=70 is 3.73x, which would put seed 42's closure anywhere
up to about 1.5 billion trials. What it does do is remove the expectation that seed 42 was
about to close: two attempts have now ended without it, at 301.4 M (wall limit) and 518.6 M
(node fault).

**Decided 2026-09-23, then revisited the same day: one fresh seed is running.** The first
call was to relaunch nothing and keep everything on k=264 and step 4. The user reopened it
and `eps1_s44` (5937978) went out: seed 44, canonical `flip`, `u_max=11`, `epsilon=1`,
`EVAL_INTERVAL=120000` to match seed 43's grid, `ACCURACY_EVERY=5`, `CHECKPOINT=on`,
`--log-coverage`, 500 h cap.

The argument that changed it: **neither previous attempt at a second seed stopped for a
reason internal to the model** — 301.4 M ended on the wall limit, 518.6 M on a node fault —
and checkpointing, which neither run had, removes both. Seed 42 is excluded because it
twice failed to open its fourth class. The seed number itself is arbitrary; 44, 45 and 46
are all untried under `epsilon = 1`.

Until it closes, **the canonical result stands on one seed and the thesis must say so**,
alongside seed 42's 518.64 M trials with three of four classes closed. At 3.73x measured
seed variance this run may not close either; 500 h at ~780 trials/s reaches about 1.4
billion trials, well past both earlier stopping points.

### `encU9_s42` was killed by the node, not by the algorithm

The `u_max` = 9 control **FAILED after 3 d 02 h** with SLURM exit `0:7` — signal 7,
SIGBUS — at MaxRSS 215 MB against 8 GB requested. Not memory, not the wall clock: a node
fault. Its last reading was 44.52 M trials, knowledge **0.2479**, accuracy 0.9030, with
`a0_change` at 0.9919 and the other three classes at zero. It was progressing.

**74 CPU-hours were lost because it had no checkpoint, and the question it was answering
is still open.** This is the first real node failure on this project and it is exactly the
case checkpointing exists for. Rerun it chained when convenient — the budget now allows it.

### The replay-volume question is unanswered, and the naive approach is unaffordable

`er70_m8`, `er70m8b` and `er70m13b` all ended **TIMEOUT at 7 d 12 h**, not out of memory,
and all three logs contain **only the header**: not one evaluation point in ~180 h each.
At `--eval-interval 60000` they never reached their first measurement, so throughput was
under 0.09 trials/s against ~6.9 for m=3. **They cost roughly 540 CPU-hours and produced
no data.**

That is itself worth stating in the thesis: scaling replay by *volume* is computationally
prohibitive well before it becomes informative, which is a direct empirical argument for
prioritising *which* samples are replayed rather than *how many*. Before retrying, drop
`--eval-interval` by an order of magnitude so something is recorded, add
`--log-coverage`, and consider k=37 where m=8 is tractable.

Finished and archived: `eps135_s43` (SUCCESS, the headline), `enc135_s45` (SUCCESS, 4th
`outcome` seed), `probe264` (the k=264 measurement). Cancelled with readings preserved:
`acc135u11`, `acc135u12`, `enc135_s44`, `encU9_s43`.

## 7. Claims corrected during the session — do not re-inherit them

These corrections include overgeneralising finite runs and misreading diagnostic
columns. Check the raw evidence and distinguish candidates from reliable rules.

- **Mark density is not the discriminator.** It looked decisive at 390 k trials; by
  10.35 M the solvable k=70 run had risen to 0.914 against k=135's 0.935.
- **The 40,000 s cap on k=70 seeds 43/44 was not too small.** Both would have
  finished inside it (13,692 s and 28,988 s). The restart was insurance those two
  did not need; only seed 46 (46,266 s) required the larger budget. A mid-climb lag
  ratio does not extrapolate, and condensation makes trials cheaper as a run
  proceeds.
- **ACS2ER with m=1 is not measurably slower than ACS2.** One k=37 comparison said
  it was; with more data k=70 seed 42 has ER *faster* (12.12 M vs 17.88 M) and seed
  43 slower (22.86 M vs 17.82 M). At the measured 3.73x seed variance, two seeds
  settle nothing. **This wrong claim has already gone out** and was corrected later.
- **It is not one starved class but two.** Seed 42 at `u_max`=11 filled one of the
  two wrong-answer classes, which is why it reads 0.75; seeds 43–45 have both at
  zero. Seed 42 is the outlier. The sent email says "the fourth class", which
  understates it.
- **`epsilon = 1` does not "work on seed 43 and do nothing for seed 42".** Claimed
  during this session from seed 42's final coverage line (`a0_nochange` = 0.0000) read
  as a property of the seed. It is a mid-run state: seed 43 sat at exactly 0.0000 on
  *its* second class until 404.5 M trials and closed at 427.9 M, while seed 42 was cut
  at 301.4 M. Similar class-level pattern, different stopping point; eventual closure is not guaranteed. The §1 table has the numbers.
  Third time a mid-run reading has been reported as a ceiling in this project.
- **A single seed at k=135 under `outcome` is not "the encoding failing".** Seed 44 is
  in a bloated regime, but seeds 42, 43, 45 and 46 all close. Report it as 4 of 5.
- **The grant was not two-thirds spent, it was seven-eighths spent.** This file carried
  "~3250 h of 5000, `sacct` returns no accounting". Both halves were wrong: `sacct`
  works on a narrow date range, and the real figure on 2026-09-08 is **4367 h**. The
  estimate-from-wall-times method was low by a third. Measure, do not extrapolate —
  §5 has the commands.
- **The `outcome` encoding does not guarantee closure on every seed.** Four seeds
  reached SUCCESS, including seed 45 at 55,560,000 trials; seed 44 was cancelled
  before success. Neither inevitable convergence nor permanent failure is established.
- **`epsilon = 1` at k=135 seed 43 does not cap at 0.7481.** It reached sampled
  knowledge 1.0000 at 427,920,000 trials. The earlier 0.9685 in-flight status is obsolete.
- **Replay volume was never measured, despite three jobs and ~540 CPU-hours.** m=8 and
  m=13 at k=70 timed out before their first evaluation point, leaving header-only logs.
  Any statement about whether more replay reaches the starved class is unsupported.
- **The starved class is not devoid of classifiers of any quality.** At seed 42,
  `u_max=11`, only 16/4,865 qdetail points show zero candidate coverage; 2,600 are
  partial and 2,249 print 1.0000. Best recorded quality is 0.823, below 0.9.
  Withdraw the discovery-failure claim and target the candidate-to-reliable gap.
- **Accuracy did not stay at 1.0000 for 325.8 M trials.** Only 769/2,715 logged
  points print 1.0000, and four-decimal rounding can hide one error in 50,000.
- **A complete address is not necessary for every correct minimal MPX rule.** The
  historical `correct` diagnostic is a narrower structural proxy, not a completeness
  test for correct candidates.
- **Re-running seed 42 was not "the highest-probability route to a second full closure".**
  This file argued it was, "well above a fresh seed of unknown cost", on the reasoning that
  seed 42 had been stopped 100 M trials before seed 43's second class opened. The rerun
  reached 518.64 M — 114 M past that point — with `a0_nochange` still at exactly 0.0000.
  The reasoning was sound and the prediction was wrong; a fresh seed is now the cheaper
  expectation, not the dearer one.
- **Address enrichment of 2 is not an early sign of learning.** This file called it the
  earlier indicator. On a finer grid it comes after the first lasting knowledge at k=37 and
  k=70 and together with it at k=135 (§6). At k=70 it does not order the seeds by when they
  finish either, so a run there cannot be judged by it.
- **The k=135 ACS2ER runs were cancelled too early.** They looked dead at one
  evaluation point per day, but the eval interval had been sized for ACS2's
  throughput. The one point they did produce showed ER touching the starved class
  (`a0_nochange` = 0.0136 where ACS2 sits at exactly zero) — with
  `matched_but_wrong` = 4549, so possibly with bad rules. Relaunched as `erfine_*`.

## 8. What to do next

The supervisor approved going after k=264 ("Koniecznie!") and asked to share the
implementation as a base for his other students, which the user agreed to — so **the
repository is a public teaching artefact as well as a thesis codebase**. Keep it that
way: README and `reports/MPX_final.md` are what an outsider reads first.

The work is sequenced, and step 1 does not need the cluster. That matters, because only
~56 h of grant are genuinely free until the extension lands.

### Step 1 — checkpointing — DONE (2026-09-10)

The blocker it removes, measured rather than argued: one k=264 seed is 700-4500
CPU-hours against a **504 h** hard queue limit, so no single job can finish one.

`--checkpoint-path` saves the population, both RNG streams (agent **and**
environment), the trial and ALP clocks, `trials_since_eval`, the accumulated
wall-clock and the peak trackers; `--checkpoint-every` adds periodic saves.
`slurm/mpx_reach.sh` takes `CHECKPOINT=on` and derives the path from size, seed and
tag. `docs/ARCHITECTURE.md` carries the design, the file format and the two decisions
that are not obvious from the code (wall-clock has two readings; the identity gate
excludes the stopping limits).

**Reviewed and corrected (2026-09-10).** The independent review of §8 step 2 found five
real defects; all are fixed and pinned by regressions. The one that mattered: a resource
cap is checked *before* the evaluation block, so a job could stop on the very batch a
measurement was due and the resumed run shifted that measurement and every later one.
Reproduced at k=20 — evaluations at 1500/2500/3500 against 1000/2000/3000 and **SUCCESS
reported at 66,500 trials instead of 67,000**. A checkpoint moved the headline metric.
`docs/ARCHITECTURE.md` lists the rest and the two challenges accepted.

**The acceptance test is determinism across the cycle** and it is in
`acs2-bench/tests/reach_regressions.rs`: three processes — whole, first half, resumed
half — for both ACS2 and ACS2ER, asserting identical trajectories *and* a byte-identical
final checkpoint. It was verified by sabotage rather than trusted
because it is green: sixteen mutations of the saved state, fifteen caught — the
sixteenth is `ee`, and that one *cannot* be caught, see below. Gates: **101 Rust tests**,
45 Python tests, P9 maze learning columns byte-identical, and `mpx_reach` output without
the flag compared line for line against the pre-checkpointing binary at k=20 over 102
learning lines.

Verified end to end outside the test harness too: a k=20 run split across **twelve**
processes by a 1 s wall cap reproduces the uninterrupted run's 134 measurements exactly
and closes at the same 67,000 trials, with the tail segments restating the verdict;
a k=264 checkpoint round-trips at 12.5 MB for 8,107 classifiers.

**Submit a chain with `--dependency=afterany`.** One checkpoint is one learning state and
nothing locks it; two segments running at once corrupt each other. `README.md` has the
loop.

Two things it deliberately does **not** do, both recorded in `ARCHITECTURE.md`:

- `ee` is serialised but cannot be covered by the test — it is written and never read,
  because PEE is not implemented.
- The archive stitching that a chained run needs was found and built with it;
  `ARCHITECTURE.md` has the rules and the mistake that reads as correct.

### Step 1a — the chain proved on the cluster — DONE (2026-09-11)

Everything before this was measured on the user's M1 with stubs standing in for SLURM. Two
dependent chains were run for real, at a total cost of **0.54 CPU-hours** measured by
`sacct -o CPUTimeRAW -X`, not inferred from the grant balance.

**The musl build links.** The checksum work brought `sha2` and its tree into `acs2-bench`,
and the cluster binary is static against musl; nothing had linked that for real.
`cargo build --release --target x86_64-unknown-linux-musl` succeeds on the login node.

**Determinism holds across architectures on the checkpointed path too.** The musl binary
saved at trial 500, resumed, and closed k=20 at **78,000 trials** — the same count the M1
produces. §2 asserts machine independence for the plain path; it now covers this one.

**Three real resumes, k=70, `smoke70` (jobs 5869130-2).** Each segment stopped on its
600 s cap, saved, and the next resumed from it:

| segment | resumed at | `since_eval` carried | measurements | ended |
|---|---|---|---|---|
| 1 | fresh | — | 9, 60 k → 540 k | 587,000 |
| 2 | 587,000 | 47,000 | 12, 600 k → 1,260 k | 1,261,500 |
| 3 | 1,261,500 | 1,500 | 14, 1,320 k → 2,100 k | 2,157,500 |

The archive stitches those three logs into **one** run of 35 points, **and the step between
every pair is exactly 60,000 with no duplicates**. That is the number to check if this is
ever touched again: the evaluation grid survived two job boundaries intact. The first review
round found this broken — a resumed run reported SUCCESS at 66,500 trials instead of 67,000
— and `since_eval` being carried and paid is what holds it.

**The reopen path, k=37, `smoke37` (jobs 5869133-5).** Segment 1 solved at 780,000 in
2.5 minutes. Segments 2 and 3 found a closed checkpoint, restated the verdict marked
`reopened=true` and exited in **one second each**. Three logs, one SUCCESS row.

Also confirmed on real hardware: the `scontrol` allocation guard did not refuse a legitimate
job; the derived checkpoint path, the per-segment log names and the `run-segment:` provenance
all behaved; and both runs left a `.prev` generation on disk. Both chains render in
`MPX70_runs.md` and `MPX37_runs.md` as ordinary single rows.

### Step 2 — independent review of the checkpointing — DONE (2026-09-10)

**Integrity follow-up (2026-09-11).** Checkpoint format 3 requires SHA-256 over the full
payload, including header and terminator, before any learning state is decoded. Versions
1 and 2 are refused; finish an existing version-2 chain with its matching executable rather
than treating an unchecked file as verified. The hashing dependency is confined to
`acs2-bench`; the core and flags-off learning path are unchanged. Corruption regressions
and the adjusted structural/resume tests were verified with ten assertion-failing Rust
mutations. State comparisons omit the checksum only because it includes wall/RSS, while
still comparing every stored learning field.

Two existing publication limits remain: rotation moves the primary checkpoint to `.prev`
before installing the new one, and directory sync errors are ignored. An interruption in
that gap leaves no primary path; the binary would start fresh unless `.prev` is restored
manually first. The integrity change detects bad contents, not missing files, and does not
claim to fix these durability/recovery limitations.

**Operational follow-up (2026-09-11).** Archive chronology now requires an initial segment
at zero and cross-checks timestamp order against recorded progress and increasing requeue
attempts. Equal timestamps across distinct jobs are refused; timestamps need an explicit
UTC offset. Missing evidence, including a checkpoint beyond the last logged evaluation,
is refused rather than silently merged. Consistent clock skew cannot be detected from
these logs alone; `ARCHITECTURE.md` records that limit. The retry-order test now states
what it covers. A failed `scontrol` process is refused even if it printed a plausible
limit before failing. The affected Python tests were each run against a reverted fix and
failed an assertion, with exactly one test selected by `unittest discover`.

Run on a second model, read-only, against a self-contained brief and a code bundle. It
ran five times — four with one model, then once with a fresh one given the whole feature
instead of a diff: five defects, then five, two, one, five and four. **Twenty-two in total and not
one false positive.** Every finding was verified against the code before acting and the worst was
reproduced by measurement first. Rounds two and three found most of their defects in code
written *between* rounds, which is the argument for reviewing the fixes and not only the
original change. Round four found nothing in its diff and one defect in the wrapper, from a
question the brief asked it to consider rather than from the code under review. The fifth,
by a reviewer with no history of the other four, found no missing learning state and no RNG
fault but five operational and reporting defects — the strongest of them a mid-chain verdict
rendered as where a run ended, which is the failure §7 catalogues four times over. One thing was **not** acted on as asked: it wanted an ownership lock on
the checkpoint, and a stale lock left by a killed job would block exactly the disaster
recovery that `a_periodic_checkpoint_outlives_a_killed_process` proves works. Job
dependencies sequence the chain instead.

The procedure below is what was followed and is worth following again.

Hand it to a **second agent** before it is trusted. This process ran twice on this
repository and both times found real defects, so it is established practice, not
ceremony:

1. Give the reviewer a **read-only** brief: change nothing, run nothing, write a report.
   Tell it what is deliberate so it does not report settled decisions as findings.
2. **Verify its findings yourself** against the code and the archive before acting.
   The last review was right about nine of ten checked claims and wrong about one (it
   claimed `slurm/mpx_status.sh` would exit on a header-only log; `set -euo pipefail`
   is not inherited by the remote `bash -s` in its heredoc).
3. Send back a fix brief that says which findings you confirmed, **and where you
   disagree with it and why** — that is where the value is. Ask for a report at the end.
4. Verify the fixes too. Last time the reviewer's own regression tests were not wired
   into any `Cargo.toml` and never ran.

For checkpointing specifically, point the reviewer at the determinism property: a
save/restore that is subtly non-identical will pass a casual reading.

### Step 3 — k=264 — chain stopped 2026-12-29 at 105.2 M trials, seed 42

**The chain ran from 2026-09-11 to 2026-12-29 and is not to be resubmitted**: `mpx_census` carried
the same run on (§6). The rest of this step records how the chain was set up.

**The chain is submitted: job 5872532 plus nine `afterany` successors (5872872-5872880),
500 h each.** Two things were measured before it went out and both changed the command
below; the original is kept after them because its reasoning still holds.

**The accuracy sweep, not the knowledge grid, is what an evaluation costs.**
`answer_accuracy` forms a match set over the whole population for each of 50,000 sampled
inputs. `evaluate_knowledge` filters to reliable classifiers first, and at k=264 that set
is empty for the whole measured range. Measured on a sequential chain so no two runs shared
a node: a knowledge evaluation is **0.3 s and flat in population**, a sweep is **4.90 ms per
classifier** and grows with it, 74x to 237x dearer over the range measured.
`--accuracy-every` separates them. Worth **2.22x** over the segment's first 1.9 M trials —
the same learning would have taken 45.9 h instead of 20.6 h. `ARCHITECTURE.md` has both
tables.

**The binary stops itself at 5.6 GB and the wrapper never exposed that.** It is not
`--mem`. Measured on this run, a population of 300,000 reaches 5.23 GB at the moment of a
save, so the default would have ended a job holding 16 GB. `RSS_CAP_GB=13` under
`--mem=16G` carries to roughly 750,000 classifiers.

The chain therefore runs with `ACCURACY_EVERY=20` and `RSS_CAP_GB=13` added, everything
else as step 3 specified. Its first measurements: checkpoint **24,905,571 B for 13,394
classifiers**, peak RSS **397.50 MB**, and the render does **not** need to stream yet.

### The decision this run walked into — settled 2026-12-29 by stopping the chain

What follows was written while the chain was the only way to reach this size.

The chain ends around **2027-04-09**: segment 4 closes about 2026-12-04, then six segments
of 20.83 days each. At 10.7 trials/s and falling it arrives at roughly **190-195 M trials**.

The estimate anchored on first-reliable-to-solution puts a solution at **178-255 M**, so the
chain covers the low end only. **Extending it is affordable**: 10,146 h of 20,000 are spent,
the six queued segments need about 3,000 h, and that leaves roughly 6,800 h — another twelve
segments if they were ever wanted. The grant expires 2027-07-24, which is the real ceiling,
not the money.

**So there is a decision, and February is when to make it**, while a resubmission still has
somewhere to run before the grant expires. Three things should inform it, and two can be
measured by then:

1. Has the population turned over? Nothing else matters as much.
2. Has `reliable` held above zero for more than the 80,000 trials it managed at 75.9 M?
3. The thesis is due March 2027. k=264 is additional research and will not deliver into it
   either way, which is why the answer may reasonably be to stop and report the boundary.

**One milestone is now late against its own scaling, and that is worth stating plainly.**
First reliable rule arrived on schedule: 7.0x from k=70 to k=135, then 5.1x to k=264. The
population peak scaled 15.3x from k=70 to k=135, which predicted a k=264 peak near 42 M
trials. At 79.5 M there is no peak. That is not a ceiling and must not be written as one —
no k=264 run has ever been observed past this point, so there is nothing to be late against
except an extrapolation from a single size step. But it is the first milestone that has not
followed the pattern, and the pattern is what the whole estimate rests on.

**Seeds 43 and 44 are not submitted, and the budget does not fit them.** One chain commits
up to 5,000 h against ~10,400 available. At the low end of the estimate (700 h/seed) three
seeds fit; at the high end (4,500 h) one does. Decide from what seed 42 actually costs.

### The original step 3, for its reasoning

**The grant was raised twice: 15,000 CPU-hours on 2026-09-11 and 20,000 on 2026-11-24.** Checkpointing is merged and proven on the cluster (Step 1a). Nothing blocks
k=264 any more.

Start it under `--encoding outcome` and `u_max = 12` — the `a + 4` analogue of the 11 that
works at 135 — with `CHECKPOINT=on`, chained jobs, and a **small `--eval-interval`**. The
large-`m` replay jobs burned ~540 h and recorded nothing because their first evaluation
point was never reached (§6); do not repeat that where a job costs 504 h.

```bash
EXPORTS="ALL,TAG=k264,CHECKPOINT=on,CHECKPOINT_EVERY=100000,U_MAX=12,ENCODING=outcome,EVAL_INTERVAL=5000"
prev=$(sbatch --parsable --time=21-00:00:00 --mem=16G --export="$EXPORTS" slurm/mpx_reach.sh 264 42 1800000)
for _ in $(seq 9); do
    prev=$(sbatch --parsable --time=21-00:00:00 --mem=16G --dependency=afterany:$prev \
        --export="$EXPORTS" slurm/mpx_reach.sh 264 42 1800000)
done
```

`afterany`, not `afterok`: a segment that stops on its wall clock has done its job. Nothing
locks a checkpoint, so overlapping segments would corrupt each other — the dependency chain
is what prevents that.

**After the first segment, read two numbers that nobody has yet: the checkpoint file size
and the peak RSS.** A save clones the population and renders it to a `String`, so it needs
roughly 2.2x the population's resident size. At k=264 a classifier is 7,504 B resident and
1,542 B as text; the smoke checkpoints were 12.5 MB at 8,107 classifiers, and the k=264
population was already 60,366 after 1.16 M trials and still growing. If those numbers come
back large, the render has to stream instead of cloning. Size `--mem` from what you measure,
not from the 16G above.

Three seeds are the target. Run the first alone, confirm the numbers, then start the others.

### Step 4 — the thesis core: prioritised experience replay

The contribution is not replay itself — ACS2ER exists and its limits are measured — but a
**prioritisation criterion aimed at the measured gap**: candidates cover a transition
class yet stay below the reliability threshold (§3). Measure candidate quality and
retention as well as reliable coverage, and compare at matched learning applications.

Two things the data already says, and both shape this:

- **Volume does not work.** Three jobs at m = 8 and 13 cost ~540 CPU-hours and recorded
  nothing (§6). Scaling replay by quantity becomes prohibitive before it becomes
  informative — which is itself the empirical argument for prioritising *which* samples.
- **The mechanism is not established.** Whether candidates fail to become reliable
  through insufficient reinforcement, conflicting updates, or replacement is unknown.
  Do not pick a criterion before measuring which of those it is.

## 9. Working with the user

- Polish in conversation; code, comments, commits and docs in English.
- He reads the code and catches real things — the `port`-vs-`implementation` framing,
  the ambiguity in "quadrant", `specyficzność` vs "condition length", the need for an
  accuracy metric. Treat his questions as signal, not as requests for reassurance.
- He stopped a run that was about to execute an MPX experiment on his laptop. Bench
  gates (tests, maze P9) are fine locally; **experiments go to the cluster**.
- Cancelling jobs, new experiment phases and anything sent to the supervisor are his
  calls. Execution inside an agreed phase is yours.
- The user keeps a private working log at `~/Desktop/acs2-notatki/kierunek.md`,
  **outside the checkout on purpose** — the repository is public. Read it: several
  choices that look arbitrary in the code were decided there. Do not copy from it into
  tracked files, do not recreate it inside the repository, and do not describe its
  contents in anything committed. Its operative directives are already reflected in §8
  here and in `PROJECT_CONTEXT.md`.

## 10. Escalating to a stronger model

The user has access to a stronger model and will relay a question to it. Ask for that
when you are genuinely stuck — but the bar matters in both directions.

**Escalate when:**
- Evidence contradicts itself and you cannot reconcile it.
- A decision is expensive to get wrong — days of cluster time, a core change that would
  break a gate, or anything going to the supervisor — and the codebase does not settle it.
- You are choosing between designs with real trade-offs and no measurement can decide,
  because the trade-off is about what the thesis should *argue*, not about what the code
  *does*.

**Do not escalate when:**
- A measurement would answer it. This project's whole method is measure-then-conclude;
  nearly every wrong turn in §7 came from reasoning where a run would have settled it.
  Run the experiment.
- Reading the source would answer it. The code is the authority on what the code does.
- You have a defensible recommendation and want it validated. Give the recommendation,
  say what you are unsure about, and let the user decide.

**The escalation prompt must stand alone.** The other model has none of this context.
Include: the specific question, the numbers behind it, what you already tried and ruled
out, and what you think the answer is and why you are not confident. Without the
"already ruled out" part you will get back suggestions this project has spent days
eliminating. Write it to the scratchpad and hand the user the file.

## 11. Standing rules

**`CLAUDE.md` at the repo root carries the operational rules** and is loaded into every
session automatically. **It is the only copy.** This section used to restate them and the
restatement went stale — it still said to push to `feature/mpx264` after that became
per-line, and it still carried a flag-default rule that the other line has since replaced.
A rule written twice is a rule that will disagree with itself. Read it there.

What lives where, which is this file's to say: measurements in `reports/`, the
implementation record in `docs/ARCHITECTURE.md`, one-off reports outside the checkout
entirely.
