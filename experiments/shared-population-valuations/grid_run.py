import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import execute as cluster
from reduction import BUILD, FAILURE, SUBMISSION
from protocols import (
    ARMS,
    CONFIG,
    HERE,
    REGISTRATION,
    REPO,
    ROOT,
    SEEDS,
    assignment,
    check_decisions,
    check_identity,
    check_rows,
    digest,
    key,
    read,
    require,
)
from pilot import batches, reservation
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase
from delivery import seal

WORK = ROOT / "stage2"
STOP = WORK / "STOP.json"
SUBMIT_STOP = WORK / "SUBMIT-STOP.json"
PRIOR = "57ee529cc60ddc5d17cdd8c428ea73385b727e4ce3fb3132a3c78885c56d2ba0"
PLAN = "a6fae8498ad837b1aedf3372a95da6b048de23db9a744acd331ace6be143a8b3"
ADDENDUM = "9bdc55b1cce204649a8c5801a07eccc128e923eab240f1167a6ea2b1a8e72c24"
APPROVAL = dict(
    cumulative_cpu_hours=220, measurements=1064, repeated_measurements=False, max_concurrent=190
)
BUDGET = APPROVAL["cumulative_cpu_hours"]


def prior():
    require(
        digest(ROOT / "STOP.json") == FAILURE and digest(ROOT / "SUBMIT-STOP.json") == SUBMISSION,
        "old stops",
    )
    x = load_plan(ROOT / "reduction/final-accounting.json", PRIOR)
    bad = [r for r in x["records"] if r["State"] != "COMPLETED" or r["ExitCode"] != "0:0"]
    require(
        not x["pending"]
        and not x["failed"]
        and x["reserved_seconds"] == 0
        and len({r["JobIDRaw"] for r in x["records"]}) == len(x["records"]) == 119
        and x["spent_seconds"] == 17137 == sum(int(r["CPUTimeRAW"]) for r in x["records"])
        and bad == x["prior_failures"]
        and [r["JobIDRaw"] for r in bad] == ["6665799"],
        "old ledger",
    )
    return x


def guard():
    require(not STOP.exists(), "measurement STOP")
    if SUBMIT_STOP.exists():
        raise cluster.SubmissionStopped("submission STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")
    prior()
    require(
        read(cluster.BINARY.parent / "binary.json") == BUILD and digest(cluster.BINARY) == BUILD["sha256"],
        "pinned binary checksum",
    )


def ledger(scheduler):
    old = prior()
    new = cluster.account(WORK / "submissions", scheduler)
    rows = old["records"] + new["records"]
    require(len({x["JobIDRaw"] for x in rows}) == len(rows), "duplicate JobIDRaw")
    state = dict(
        new,
        records=rows,
        spent_seconds=old["spent_seconds"] + new["spent_seconds"],
        prior_failures=old["prior_failures"],
        prior_sha256=PRIOR,
    )
    require_budget(0, state, 0, BUDGET)
    return state


def schedule():
    p = load_plan(HERE / "plan.json", PLAN)
    require(
        digest(HERE / "registration.md") == REGISTRATION == p["registration"]
        and digest(HERE / "addendum.md") == ADDENDUM
        and p["measurement"] == BUILD
        and p["partition"] == cluster.PARTITION
        and p["max_concurrent"] == APPROVAL["max_concurrent"],
        "registered sources",
    )
    scout, rest = [], []
    for pack in p["packs"]:
        t, a, seeds = pack["task"], pack["arm"], pack["seeds"]
        batch = dict(limit=pack["limit_seconds"], runs=[assignment(t, a, s) for s in seeds])
        (scout if t == "maze4" and seeds == list(range(43, 48)) else rest).append(batch)
    require(len(scout) == 2 and len({x["limit"] for x in scout}) == 1, "two scouts")
    groups = {"scout": (scout[0]["limit"], 2, scout)}
    for limit, slots, items in batches(rest, p["max_concurrent"]):
        groups[f"grid-{limit}"] = (limit, slots, items)
    parts = {
        name: dict(limit=limit, slots=slots, runs=[x["runs"] for x in items], memory=p["memory_mib"])
        for name, (limit, slots, items) in groups.items()
    }
    keys = [key(r) for item in parts.values() for batch in item["runs"] for r in batch]
    require(
        len(keys) == APPROVAL["measurements"] == p["runs"]
        and set(keys) == {key(assignment(t, a, s)) for t in CONFIG for a in ARMS for s in SEEDS[1:]}
        and sum(len(x["runs"]) for x in parts.values()) == p["tasks"] == 314
        and sum(map(reservation, parts.values())) == p["reservation_seconds"]
        and sum(x["slots"] for k, x in parts.items() if k != "scout") <= p["max_concurrent"],
        "grid coverage",
    )
    parts["analysis"] = dict(limit=21600, slots=1, runs=[], memory=16384)
    return parts


def manifest(part, commit):
    return dict(
        **schedule()[part],
        part=part,
        commit=commit,
        plan=PLAN,
        registration=REGISTRATION,
        addendum=ADDENDUM,
        prior=PRIOR,
        measurement=BUILD,
        approval=APPROVAL,
        failure=FAILURE,
        submission=SUBMISSION,
        wrapper=digest(cluster.JOB),
        sources={f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
    )


def submit(part, commit, chain, scheduler):
    guard()
    names = list(schedule())
    require(
        list(chain) == names[: names.index(part)]
        and all(read(WORK / "submissions" / (k + ".json"))["job"] == job for k, job in chain.items()),
        "fresh chain",
    )
    item = manifest(part, commit)
    path = WORK / "assignments" / (part + ".json")
    receipt = WORK / "submissions" / path.name
    require(not path.exists() and not receipt.exists(), "duplicate submission")
    atomic_json(path, item)
    name = "tu-spv2-" + part + "-" + uuid4().hex[:8]
    cmd = [
        "sbatch",
        "--parsable",
        "--partition=" + cluster.PARTITION,
        "--cpus-per-task=1",
        "--no-requeue",
        "--job-name=" + name,
        "--time=" + str(item["limit"] // 60),
        "--mem=" + str(item["memory"]) + "M",
        "--chdir=" + str(REPO),
        "--output=" + str(WORK / "logs/%A_%a.out"),
        "--error=" + str(WORK / "logs/%A_%a.err"),
    ]
    n = len(item["runs"])
    if n:
        cmd.append(f"--array=0-{n - 1}%{item['slots']}")
    if part == "scout":
        cmd.append("--hold")
    else:
        deps = chain.values() if part == "analysis" else [chain["scout"]]
        cmd.extend(["--dependency=afterok:" + ":".join(map(str, deps)), "--kill-on-invalid-dep=yes"])
    cmd.extend([str(cluster.JOB), str(Path(__file__).resolve()), str(path), digest(path)])
    state = ledger(scheduler)
    require(not state["failed"], "prior grid failure")
    charge = reservation(item)
    bound = require_budget(0, state, charge, BUDGET)
    quota = cluster.grant(charge, max(1, n), scheduler)
    require(quota["account_tasks"] + max(1, n) <= 484, "account slots")
    require(load_plan(path, cmd[-1]) == manifest(part, commit) == item, "manifest drift")
    test = cluster.admission(scheduler, cmd)
    evidence = dict(job=None, manifest=item, command=cmd, grant=quota, prior=state, test=test, bound=bound)
    guard()
    require(load_plan(path, cmd[-1]) == manifest(part, commit), "changed assignment")
    atomic_json(receipt, evidence)
    try:
        job, response = scheduler.submit(cmd, cluster.USER, name)
    except cluster.SubmissionAbsent as error:
        atomic_json(receipt, dict(evidence, submission_state="not_accepted", error=str(error)))
        raise
    atomic_json(receipt, dict(evidence, job=job, response=response))
    print(part, job, "bound CPU-h", bound / 3600, flush=True)
    return job


def start(commit, scheduler):
    guard()
    parts = schedule()
    require_budget(0, prior(), sum(map(reservation, parts.values())), BUDGET)
    WORK.mkdir()
    for folder in ("logs", "submissions", "assignments", "runs", "slurm-commands"):
        (WORK / folder).mkdir()
    chain = {}
    for part in parts:
        chain[part] = submit(part, commit, chain, scheduler)
    guard()
    scheduler.release(chain["scout"], cluster.USER)


def measure(batch, allocation, deadline):
    for r in batch:
        guard()
        folder = WORK / "runs" / key(r)
        folder.mkdir()
        cmd = [str(cluster.BINARY), json.dumps(r, separators=(",", ":")), str(folder)]
        job = os.environ["SLURM_JOB_ID"]
        atomic_json(folder / "intent.json", dict(run=r, job=job, command=cmd, allocation=allocation))
        guard()
        usage = cluster.process(cmd, folder, deadline - time.monotonic(), STOP)
        atomic_json(folder / "resources.json", usage)
        path = folder / "measurements.jsonl"
        with path.open("rb") as stream:
            evidence = check_rows([json.loads(line) for line in stream], r, BUILD["commit"])
        check_identity(evidence, r)
        atomic_json(folder / "identity.json", evidence)
        decisions = folder / "decisions.jsonl"
        count = check_decisions(decisions, r)
        atomic_json(
            folder / "receipt.json",
            dict(
                run=r,
                job=job,
                binary=BUILD,
                usage=usage,
                sha256=digest(path),
                decisions=count,
                decisions_sha256=digest(decisions),
            ),
        )


def results(scheduler):
    from grid_analysis import generate, check_outputs

    state = ledger(scheduler)
    require(
        not state["failed"]
        and state["pending"] == [os.environ["SLURM_JOB_ID"]]
        and len(state["records"]) == 119 + 314 + 1,
        "analysis gate",
    )
    atomic_json(WORK / "accounting.json", state)
    copies = []
    for name in ("tables", "repeat"):
        guard()
        dst = WORK / name
        generate(ROOT, WORK, state, dst)
        copies.append(check_outputs(dst))
    require(copies[0] == copies[1], "regeneration")
    guard()
    seal(WORK)


def worker(path, sha, scheduler):
    guard()
    data = load_plan(path, sha)
    part, commit = data["part"], data["commit"]
    cluster.pin(commit)
    require(
        path == WORK / "assignments" / (part + ".json") and data == manifest(part, commit), "assignment"
    )
    index, allocation, remaining = cluster.verify_allocation(
        data, len(data["runs"]), data["memory"], scheduler
    )
    require(
        os.environ["SLURM_JOB_PARTITION"] == cluster.PARTITION
        and cluster.EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "worker node",
    )
    guard()
    if part == "analysis":
        results(scheduler)
    else:
        measure(data["runs"][index], allocation, time.monotonic() + remaining)


def status(scheduler):
    state = ledger(scheduler)
    if state["failed"] and not SUBMIT_STOP.exists():
        stop_phase(SUBMIT_STOP, dict(failed=state["failed"]))
    if not state["pending"]:
        atomic_json(WORK / "final-accounting.json", state)
    print({k: len(v) if isinstance(v, list) else v for k, v in state.items() if k != "raw"})


def main(args):
    scheduler = cluster.Slurm(WORK / "slurm-commands")
    try:
        if args[0] == "worker":
            return worker(Path(args[1]), args[2], scheduler)
        cluster.pin(args[1])
        if args[0] == "status":
            require(WORK.exists(), "missing submission")
            return status(scheduler)
        require(args[0] == "start" and not WORK.exists(), "one fresh submission only")
        start(args[1], scheduler)
    except cluster.SubmissionStopped:
        raise
    except BaseException as error:
        path = STOP if args[0] == "worker" else SUBMIT_STOP
        if WORK.exists() and not path.exists():
            stop_phase(path, dict(error=str(error), args=args))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
