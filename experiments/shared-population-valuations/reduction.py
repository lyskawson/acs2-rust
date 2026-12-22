import os
import sys
from pathlib import Path
from uuid import uuid4

import execute as cluster
from control import generate
from delivery import seal
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase
from protocols import HERE, REPO, ROOT, REGISTRATION, digest, require, runs

WORK = ROOT / "reduction"
STOP = WORK / "STOP.json"
SUBMIT_STOP = WORK / "SUBMIT-STOP.json"
PRIOR = "7f68be25ff588e064b64ab75fd56841ef88c206902deb2d2194ad7e3ef2226ac"
FAILURE = "2adb08887f6dee12212bf7998a809c00c5b3a5fb3cc59b35eceacbf83912f46a"
SUBMISSION = "c480701e87c201c4e3f44f3418c82d4a46ee6d1fb3c609b23aef57b631863a19"
BUILD = dict(
    commit="7cda4595bff69fa4eb145c946ac8ce38c4c09013",
    sha256="d5e910ebe309b0eaad832e35f7a61ffab51e991cfa7c184c950f8906b2ee0c22",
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
            and state["spent_seconds"] == 17003 == sum(int(r["CPUTimeRAW"]) for r in state["records"])
            and len(state["records"]) == len(records(state)) == 118
            and [x["JobIDRaw"] for x in state["failed"]] == ["6665799"],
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
    require_budget(0, combined, 0, cluster.BUDGET)
    return combined


def guard():
    require(not STOP.exists(), "reduction STOP")
    if SUBMIT_STOP.exists():
        raise cluster.SubmissionStopped("submission STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")
    require(
        digest(ROOT / "STOP.json") == FAILURE and digest(ROOT / "SUBMIT-STOP.json") == SUBMISSION,
        "only the completed measurements with the known export failure qualify",
    )
    require(
        cluster.read(ROOT / "build/binary.json") == BUILD and digest(cluster.BINARY) == BUILD["sha256"],
        "measurement binary differs",
    )


def manifest(commit):
    pilot, controls = runs()
    return dict(
        part="reduction",
        commit=commit,
        registration=REGISTRATION,
        prior=PRIOR,
        measurement=BUILD,
        failure=FAILURE,
        submission=SUBMISSION,
        limit=6000,
        memory=8192,
        runs=[],
        budget=cluster.BUDGET,
        inputs=pilot + controls,
        wrapper=digest(cluster.JOB),
        driver=digest(Path(__file__)),
        analysis=digest(HERE / "control.py"),
    )


def submit(commit, scheduler):
    guard()
    item = manifest(commit)
    for folder in ("tables", "repeat", "delivery"):
        require(not (ROOT / folder).exists(), "existing output")
    WORK.mkdir()
    (WORK / "submissions").mkdir()
    path = WORK / "assignment.json"
    atomic_json(path, item)
    state = ledger(scheduler)
    bound = require_budget(0, state, item["limit"], cluster.BUDGET)
    quota = cluster.grant(item["limit"], 1, scheduler)
    require(quota["account_tasks"] < 484, "account slots")
    name = "tu-spv-reduction-" + uuid4().hex[:8]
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
    for folder in ("tables", "repeat"):
        guard()
        generate(ROOT, state, ROOT / folder)

    def hashes(name):
        return {p.name: digest(p) for p in (ROOT / name).iterdir()}

    require(hashes("tables") == hashes("repeat"), "reduction changed")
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
