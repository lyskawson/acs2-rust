import os
import sys
from pathlib import Path
from uuid import uuid4

import dispatch
from inputs import ROOT, require
from dispatch import prior as cluster, REPO, digest, seal
from tables import generate
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase

WORK = ROOT / "reduction"
STOP = WORK / "STOP.json"
SUBMIT_STOP = WORK / "SUBMIT-STOP.json"
PRIOR = "cea3e365035d9cc11d3a59006d804a0fda14c2023cec1aa1064cabeffe5b1558"
FAILURE = "a8aec73eec218cd00bb8e8913fa8284f128026eca18c512d19723a0c0401127f"
FIRST = "f2446c9b4170ef19402e29a0be19968c19678556aa8b65f2103c5888de76dbfc"
BUILD = dict(
    commit="95fac85d16bc701c746d8fa6b4a6e9ddf24b5da3",
    sha256="cad01c92a0851cce502e1ccae51639c086008a0e9cd0fd9b841d7f0050370da8",
)


def verify_prior(old, current):
    def records(x):
        return {
            (r["JobIDRaw"], r["JobID"], r["State"], r["ExitCode"], r["CPUTimeRAW"]) for r in x["records"]
        }

    for state in (old, current):
        require(
            not state["pending"]
            and state["reserved_seconds"] == 0
            and state["spent_seconds"] == 838 == sum(int(r["CPUTimeRAW"]) for r in state["records"])
            and len(state["records"]) == len(records(state)) == 22
            and [x["JobIDRaw"] for x in state["failed"]] == ["6755683"],
            "prior allocation scope",
        )
    require(records(old) == records(current), "prior allocations changed")


def ledger(scheduler):
    prior = load_plan(ROOT / "final-accounting.json", PRIOR)
    verify_prior(prior, cluster.account(ROOT / "submissions", scheduler))
    new = cluster.account(WORK / "submissions", scheduler)
    rows = prior["records"] + new["records"]
    require(len({x["JobIDRaw"] for x in rows}) == len(rows), "duplicate JobIDRaw")
    combined = dict(
        new,
        records=rows,
        spent_seconds=prior["spent_seconds"] + new["spent_seconds"],
        prior_failures=prior["failed"],
        prior_sha256=PRIOR,
    )
    require_budget(0, combined, 0, dispatch.BUDGET)
    return combined


def guard():
    require(not STOP.exists(), "reduction STOP")
    if SUBMIT_STOP.exists():
        raise cluster.SubmissionStopped("submission STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")
    require(
        digest(ROOT / "STOP.json") == FAILURE and digest(ROOT / "tables/A.csv") == FIRST,
        "export failure identity",
    )
    require(dispatch.binary_identity(BUILD["commit"]) == BUILD, "measurement build")


def manifest(commit):
    return dict(
        dispatch.manifest("analysis", commit),
        part="reduction",
        prior=PRIOR,
        measurement=BUILD,
        failure=FAILURE,
        first=FIRST,
        inputs=dispatch.schedule()["short"]["runs"],
    )


def submit(commit, scheduler):
    guard()
    item = manifest(commit)
    require(
        not (ROOT / "delivery").exists()
        and sorted(p.name for p in (ROOT / "tables").iterdir()) == ["A.csv"],
        "existing output",
    )
    WORK.mkdir()
    (WORK / "submissions").mkdir()
    path = WORK / "assignment.json"
    atomic_json(path, item)
    state = ledger(scheduler)
    bound = require_budget(0, state, item["limit"], dispatch.BUDGET)
    quota = cluster.grant(item["limit"], 1, scheduler)
    require(quota["account_tasks"] < 484, "account slots")
    name = "tu-vsd-reduction-" + uuid4().hex[:8]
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
        "--output=" + str(WORK / "%j.out"),
        "--error=" + str(WORK / "%j.err"),
        "--hold",
        str(cluster.JOB),
        str(Path(__file__).resolve()),
        str(path),
        digest(path),
    ]
    require(load_plan(path, cmd[-1]) == manifest(commit), "manifest drift")
    test = cluster.admission(scheduler, cmd)
    evidence = dict(job=None, manifest=item, command=cmd, grant=quota, prior=state, test=test, bound=bound)
    receipt = WORK / "submissions/reduction.json"
    guard()
    require(load_plan(path, cmd[-1]) == manifest(commit), "manifest changed")
    atomic_json(receipt, evidence)
    require(cluster.grant(item["limit"], 1, scheduler)["account_tasks"] < 484, "account slots")
    job, response = scheduler.submit(cmd, cluster.USER, name)
    atomic_json(receipt, dict(evidence, job=job, response=response))
    scheduler.release(job, cluster.USER)
    print("reduction", job, "cumulative bound", bound / 3600)


def worker(path, sha, scheduler):
    guard()
    item = load_plan(path, sha)
    cluster.pin(item["commit"])
    require(path == WORK / "assignment.json" and item == manifest(item["commit"]), "assignment")
    cluster.verify_allocation(item, 0, item["memory"], scheduler)
    require(
        os.environ["SLURM_JOB_PARTITION"] == cluster.PARTITION
        and cluster.EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "node",
    )
    state = ledger(scheduler)
    require(not state["failed"] and state["pending"] == [os.environ["SLURM_JOB_ID"]], "reduction only")
    atomic_json(WORK / "accounting.json", state)
    out = WORK / "tables"
    generate(out, BUILD, state)
    require(digest(out / "A.csv") == FIRST, "first table identity")
    for name in "BCDEFG":
        dest = ROOT / "tables" / (name + ".csv")
        require(not dest.exists(), "existing table")
        (out / dest.name).rename(dest)
    (out / "A.csv").unlink()
    out.rmdir()
    guard()
    seal(ROOT)


def main(args):
    scheduler = cluster.Slurm(WORK / "slurm-commands")
    try:
        if args[0] == "worker":
            return worker(Path(args[1]), args[2], scheduler)
        cluster.pin(args[1])
        if args[0] == "status":
            state = ledger(scheduler)
            if state["failed"]:
                stop_phase(SUBMIT_STOP, dict(failed=state["failed"]))
            if not state["pending"]:
                atomic_json(WORK / "final-accounting.json", state)
            print({k: len(v) if isinstance(v, list) else v for k, v in state.items() if k != "raw"})
            return
        require(args[0] == "start" and not WORK.exists(), "one reduction only")
        submit(args[1], scheduler)
    except cluster.SubmissionStopped:
        raise
    except BaseException as error:
        if WORK.exists():
            stop_phase(STOP if args[0] == "worker" else SUBMIT_STOP, dict(error=str(error), args=args))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
