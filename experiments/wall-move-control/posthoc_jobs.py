import os
import sys
from pathlib import Path
from uuid import uuid4

from launch import HERE, REGISTRATION, REPO, ROOT, SUBMIT_LIMIT, digest, prior, reservation
from posthoc import ARMS, CONFIG, DELIVERY, LABEL, SEEDS, full_run, members, parent, require, run, save
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase

WORK = ROOT / "posthoc"
TARGET = ROOT / "posthoc.csv"
BUDGET = 4
STOP = WORK / "STOP.json"


def manifest(part, commit):
    require(digest(HERE / "registration.md") == REGISTRATION, "registration drift")
    require(part in ("seeds", "table"), "post hoc stage")
    packs = [list(SEEDS[i : i + 2]) for i in range(0, len(SEEDS), 2)] if part == "seeds" else []
    return {
        "analysis": LABEL,
        "part": part,
        "commit": commit,
        "delivery": DELIVERY,
        "registration": REGISTRATION,
        "runs": packs,
        "limit": 1200 if packs else 600,
        "memory": 4096,
        "wrapper": digest(prior.JOB),
        "assignments": [full_run(t, a, s) for pack in packs for s in pack for t in CONFIG for a in ARMS],
        "sources": {p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
    }


def guard():
    require(WORK.resolve().is_relative_to(Path("/lustre/pd03")) and not STOP.exists(), "post hoc guard")


def account(slurm):
    state = prior.account(WORK / "submissions", slurm)
    require_budget(0, state, 0, BUDGET)
    return state


def submit(slurm, part, commit, dependency=None):
    guard()
    info = manifest(part, commit)
    path = WORK / f"{part}.json"
    receipt = WORK / "submissions" / path.name
    require(not path.exists() and not receipt.exists(), "duplicate post hoc job")
    atomic_json(path, info)
    sha = digest(path)
    name = f"tu-wmc-posthoc-{part}-{uuid4().hex[:8]}"
    n = len(info["runs"])
    cmd = [
        "sbatch",
        "--parsable",
        "--partition=" + prior.PARTITION,
        "--cpus-per-task=1",
        "--no-requeue",
        "--job-name=" + name,
        "--time=" + str(info["limit"] // 60),
        "--mem=4096M",
        "--chdir=" + str(REPO),
        "--output=" + str(WORK / "%A_%a.out"),
        "--error=" + str(WORK / "%A_%a.err"),
    ]
    if n:
        cmd.extend(["--hold", f"--array=0-{n - 1}%{n}"])
    else:
        require(
            dependency and parent.read(receipt.with_name("seeds.json"))["job"] == dependency,
            "post hoc dependency",
        )
        cmd.extend([f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"])
    cmd.extend([str(prior.JOB), str(Path(__file__).resolve()), str(path), sha])
    state = account(slurm)
    require(not state["failed"], "failed post hoc job")
    charge = reservation(info)
    bound = require_budget(0, state, charge, BUDGET)

    def check():
        guard()
        quota = prior.grant(charge, n or 1, slurm)
        require(quota["account_tasks"] + (n or 1) <= SUBMIT_LIMIT, "account slots")
        require(load_plan(path, sha) == manifest(part, commit), "post hoc manifest drift")
        return quota

    check()
    test = prior.admission(slurm, cmd)
    evidence = {
        "job": None,
        "manifest": info,
        "command": cmd,
        "prior": state,
        "bound": bound,
        "test": test,
        "grant": check(),
    }
    atomic_json(receipt, evidence)
    try:
        job, response = slurm.submit(cmd, prior.USER, name)
    except prior.SubmissionAbsent as error:
        atomic_json(receipt, dict(evidence, submission_state="not_accepted", error=str(error)))
        raise
    atomic_json(receipt, dict(evidence, job=job, response=response))
    print("post hoc", part, job, bound / 3600, "CPU-h", flush=True)
    return job


def start(commit):
    prior.pin(commit)
    guard()
    require(not WORK.exists() and not TARGET.exists(), "fresh post hoc output required")
    members()
    WORK.mkdir()
    for name in ("submissions", "slurm-commands", "seeds"):
        (WORK / name).mkdir()
    slurm = prior.Slurm(WORK / "slurm-commands")
    try:
        parts = [manifest(p, commit) for p in ("seeds", "table")]
        tasks = sum(len(p["runs"]) or 1 for p in parts)
        seconds = sum(map(reservation, parts))
        quota = prior.grant(seconds, tasks, slurm)
        require(
            seconds <= 3600 * BUDGET and quota["account_tasks"] + tasks <= SUBMIT_LIMIT, "post hoc limits"
        )
        first = submit(slurm, "seeds", commit)
        submit(slurm, "table", commit, first)
        guard()
        slurm.release(first, prior.USER)
    except BaseException as error:
        stop_phase(STOP, {"operation": "post hoc submit", "error": str(error)})
        raise


def worker(path, sha):
    guard()
    info = load_plan(path, sha)
    commit = info["commit"]
    prior.pin(commit)
    part = info["part"]
    require(path == WORK / f"{part}.json" and info == manifest(part, commit), "post hoc manifest")
    slurm = prior.Slurm(WORK / "slurm-commands")
    index, _, _ = prior.verify_allocation(info, len(info["runs"]), info["memory"], slurm)
    require(
        os.environ["SLURM_JOB_PARTITION"] == prior.PARTITION
        and prior.EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "compute node",
    )
    if part == "seeds":
        for seed in info["runs"][index]:
            data = {a: {} for a in ARMS}
            for a in ARMS:
                for t in CONFIG:
                    guard()
                    data[a][t] = run(t, a, seed)
            atomic_json(
                WORK / "seeds" / f"{seed}.json",
                {"analysis": LABEL, "seed": seed, "commit": commit, "data": data},
            )
    else:
        state = account(slurm)
        require(
            not state["failed"] and state["pending"] == [os.environ["SLURM_JOB_ID"]], "post hoc dependency"
        )
        save(WORK / "seeds", TARGET, commit)
        atomic_json(WORK / "sha256.json", {TARGET.name: digest(TARGET)})


def main(args):
    if len(args) == 2 and args[0] == "start":
        start(args[1])
    elif len(args) == 3 and args[0] == "worker":
        try:
            worker(Path(args[1]), args[2])
        except BaseException as error:
            stop_phase(
                STOP,
                {"operation": "post hoc worker", "job": os.environ.get("SLURM_JOB_ID"), "error": str(error)},
            )
            raise
    elif args == ["status"]:
        state = account(prior.Slurm(WORK / "slurm-commands"))
        if not state["pending"]:
            atomic_json(WORK / "accounting.json", state)
        print({k: state[k] for k in ("spent_seconds", "reserved_seconds", "failed", "pending")})
        if STOP.exists():
            print(STOP.read_text())
    else:
        raise SystemExit("posthoc_jobs.py start COMMIT | status")


if __name__ == "__main__":
    main(sys.argv[1:])
