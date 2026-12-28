import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from protocols import (
    HERE,
    REGISTRATION,
    REPO,
    ROOT,
    check_decisions,
    check_rows,
    digest,
    key,
    read,
    require,
    runs,
)
from control import generate
from grid_protocol import load_plan, atomic_json, require_budget, stop_phase
from delivery import seal

sys.path.append(str(HERE.parent / "trajectory-utility-greedy-share"))
from pilot import EXPECTED_CPU, JOB, PARTITION, USER, account, grant, pin, process, verify_allocation
from slurm_commands import Slurm, SubmissionAbsent, command_failed

BUDGET = 80
BUILD = HERE / "build.sh"
BINARY = ROOT / "build" / HERE.name
STOP = ROOT / "STOP.json"
SUBMIT_STOP = ROOT / "SUBMIT-STOP.json"
LIMITS = dict(build=20, e3=165, e2=115, e1=65, short=14, control=50, results=100)


class SubmissionStopped(ValueError):
    pass


def guard():
    require(not STOP.exists(), "measurement STOP")
    if SUBMIT_STOP.exists():
        raise SubmissionStopped("submission STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")


def batches():
    pilot, controls = runs()
    groups = {name: [] for name in LIMITS}
    for r in pilot:
        group = next((name for name in ("e1", "e2", "e3") if r["task"] == "maze" + name + "_alcs"), "short")
        groups[group].append([r])
    groups["control"] = [controls[i::60] for i in range(60)]
    require(
        sum(max(1, len(batch)) * LIMITS[p] for p, batch in groups.items()) <= BUDGET * 60, "grid budget"
    )
    return groups


def manifest(part, commit):
    return dict(
        part=part,
        commit=commit,
        registration=REGISTRATION,
        runs=batches()[part],
        limit=LIMITS[part] * 60,
        memory=8192 if part in ("build", "results") else 4096,
        budget=BUDGET,
        wrapper=digest(JOB),
        driver=digest(Path(__file__)),
        build=digest(BUILD),
    )


def admission(scheduler, cmd):
    for i in range(3):
        receipt = scheduler.action(["sbatch", "--test-only", *cmd[1:]])
        if not command_failed(receipt):
            return receipt
        if i < 2:
            time.sleep(60)
    raise RuntimeError(f"sbatch --test-only failed three times: {receipt}")


def ledger(scheduler):
    state = account(ROOT / "submissions", scheduler)
    require_budget(0, state, 0, BUDGET)
    return state


def status(scheduler):
    state = ledger(scheduler)
    if state["failed"]:
        stop_phase(SUBMIT_STOP, dict(failed=state["failed"]))
    if not state["pending"]:
        atomic_json(ROOT / "final-accounting.json", state)
    print({k: len(v) if isinstance(v, list) else v for k, v in state.items() if k != "raw"})
    return state


def submit(part, commit, chain, scheduler):
    guard()
    expected = list(LIMITS)[: list(LIMITS).index(part)]
    require(list(chain) == expected, "one fresh chain in registration order")
    item = manifest(part, commit)
    path = ROOT / "assignments" / (part + ".json")
    receipt = ROOT / "submissions" / path.name
    require(not path.exists() and not receipt.exists(), "duplicate submission")
    atomic_json(path, item)
    name = "tu-spv-" + part + "-" + uuid4().hex[:8]
    cmd = [
        "sbatch",
        "--parsable",
        "--partition=" + PARTITION,
        "--cpus-per-task=1",
        "--no-requeue",
        "--job-name=" + name,
        "--time=" + str(item["limit"] // 60),
        "--mem=" + str(item["memory"]) + "M",
        "--chdir=" + str(REPO),
        "--output=" + str(ROOT / "logs/%A_%a.out"),
        "--error=" + str(ROOT / "logs/%A_%a.err"),
    ]
    n = len(item["runs"])
    if n:
        cmd.append(f"--array=0-{n - 1}%{n}")
    if part == "build":
        cmd.append("--hold")
    else:
        deps = [j for k, j in chain.items() if k != "build"] if part == "results" else [chain["build"]]
        cmd.extend(["--dependency=afterok:" + ":".join(map(str, deps)), "--kill-on-invalid-dep=yes"])
    cmd.extend([str(JOB), str(Path(__file__).resolve()), str(path), digest(path)])
    state = ledger(scheduler)
    require(not state["failed"], "prior failure")
    charge = max(1, n) * item["limit"]
    bound = require_budget(0, state, charge, BUDGET)
    quota = grant(charge, max(1, n), scheduler)
    require(quota["account_tasks"] + max(1, n) <= 484, "account slots")
    require(load_plan(path, digest(path)) == manifest(part, commit) == item, "manifest drift")
    test = admission(scheduler, cmd)
    evidence = dict(job=None, manifest=item, command=cmd, grant=quota, prior=state, test=test, bound=bound)
    guard()
    require(load_plan(path, cmd[-1]) == manifest(part, commit), "changed assignment")
    atomic_json(receipt, evidence)
    try:
        job, response = scheduler.submit(cmd, USER, name)
    except SubmissionAbsent as error:
        atomic_json(receipt, dict(evidence, submission_state="not_accepted", error=str(error)))
        raise
    atomic_json(receipt, dict(evidence, job=job, response=response))
    print(part, job, "bound CPU-h", bound / 3600, flush=True)
    return job


def dispatch(action, commit):
    pin(commit)
    scheduler = Slurm(ROOT / "slurm-commands")
    if action == "status":
        require(ROOT.exists(), "study missing")
        return status(scheduler)
    require(action == "start" and not ROOT.exists(), "only a fresh authorized submission")
    guard()
    ROOT.mkdir()
    for folder in ("logs", "submissions", "assignments", "build", "runs", "slurm-commands"):
        (ROOT / folder).mkdir()
    project = subprocess.check_output(["lfs", "project", "-d", str(ROOT.resolve())], text=True).split()[0]
    atomic_json(
        ROOT / "disk.json",
        dict(quota=subprocess.check_output(["lfs", "quota", "-p", project, "/lustre/pd03"], text=True)),
    )
    chain = {}
    for part in LIMITS:
        chain[part] = submit(part, commit, chain, scheduler)
    guard()
    scheduler.release(chain["build"], USER)


def measure(batch, binary, allocation, deadline):
    for r in batch:
        guard()
        folder = ROOT / "runs" / key(r)
        folder.mkdir()
        cmd = [str(BINARY), json.dumps(r, separators=(",", ":")), str(folder)]
        job = os.environ["SLURM_JOB_ID"]
        atomic_json(folder / "intent.json", dict(run=r, job=job, command=cmd, allocation=allocation))
        guard()
        usage = process(cmd, folder, deadline - time.monotonic(), STOP)
        atomic_json(folder / "resources.json", usage)
        path = folder / "measurements.jsonl"
        with path.open("rb") as stream:
            rows = [json.loads(line) for line in stream]
        evidence = check_rows(rows, r, binary["commit"])
        if evidence:
            atomic_json(folder / "identity.json", evidence)
        del rows
        decisions = folder / "decisions.jsonl"
        count = check_decisions(decisions, r)
        atomic_json(
            folder / "receipt.json",
            dict(
                run=r,
                job=job,
                binary=binary,
                usage=usage,
                sha256=digest(path),
                decisions=count,
                decisions_sha256=digest(decisions),
            ),
        )


def results(scheduler):
    state = ledger(scheduler)
    require(not state["failed"] and set(state["pending"]) == {os.environ["SLURM_JOB_ID"]}, "results gate")
    atomic_json(ROOT / "accounting.json", state)
    for name in ("tables", "repeat"):
        guard()
        generate(ROOT, state, ROOT / name)

    def hashes(folder):
        return {p.name: digest(p) for p in (ROOT / folder).iterdir()}

    require(hashes("tables") == hashes("repeat"), "regeneration")
    guard()
    seal(ROOT)


def worker(path, sha):
    guard()
    data = load_plan(path, sha)
    part, commit = data["part"], data["commit"]
    pin(commit)
    require(
        path == ROOT / "assignments" / (part + ".json") and data == manifest(part, commit), "assignment"
    )
    scheduler = Slurm(ROOT / "slurm-commands")
    index, allocation, remaining = verify_allocation(data, len(data["runs"]), data["memory"], scheduler)
    require(
        os.environ["SLURM_JOB_PARTITION"] == PARTITION
        and EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "worker node",
    )
    guard()
    if part == "build":
        subprocess.run(["bash", str(BUILD), str(REPO), commit], check=True)
        shutil.copy2(REPO / "target/x86_64-unknown-linux-musl/release" / HERE.name, BINARY)
        atomic_json(BINARY.parent / "binary.json", dict(commit=commit, sha256=digest(BINARY)))
        return
    binary = read(BINARY.parent / "binary.json")
    require(binary == dict(commit=commit, sha256=digest(BINARY)), "binary checksum or commit")
    if part == "results":
        results(scheduler)
    else:
        measure(data["runs"][index], binary, allocation, time.monotonic() + remaining)


def main(args):
    measuring = args[:1] == ["worker"]
    try:
        if measuring:
            worker(Path(args[1]), args[2])
        else:
            dispatch(*args)
    except SubmissionStopped:
        raise
    except BaseException as error:
        path = STOP if measuring else SUBMIT_STOP
        if ROOT.exists() and not path.exists():
            stop_phase(path, dict(error=str(error), args=args))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
