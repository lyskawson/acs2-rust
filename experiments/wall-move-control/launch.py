import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from walks import (
    ARMS,
    CONFIG,
    DIAGNOSTIC_SHA,
    HERE,
    ROOT,
    SEEDS,
    full_run,
    parent,
    reduce_run,
    replay_gate,
    replay_seed,
    require,
)
import execute as prior
from delivery import seal, verify
from grid_protocol import atomic_json, require_budget, stop_phase
from inputs import SOURCE, STUDY
from pilot import reservation
from protocol import REPO, digest, key, load_plan, read

REGISTRATION = "b8001afbe2fc420303c2a82ba8f0b431fe813faa72f1ef6842ed518b0f044533"
BUDGET = 300
STOP = ROOT / "STOP.json"
SUBMIT_STOP = ROOT / "SUBMIT-STOP.json"
BINARY = ROOT / "build" / STUDY.name
SUBMIT_LIMIT = 484
BUILD = STUDY / "build.sh"


def schedule():
    require(
        digest(STUDY / "registration.md")
        == "b73d440d5dab84074dffc794b55fa4b72b38d99f00a9d9827ff7ea9005cd9b68",
        "source registration drift",
    )
    require(digest(HERE / "registration.md") == REGISTRATION, "registration drift")
    large = ("mazee3_alcs", "mazee2_alcs", "mazee1_alcs")
    short = [t for t in CONFIG if t not in large]
    heavy = ["cassandra4x4_alcs", "miyazakia_alcs", "miyazakib_alcs"]
    rest = [t for t in short if t not in heavy]
    groups = [[t] for t in large] + [[t, *rest[i::3]] for i, t in enumerate(heavy)]
    parts = {
        "build": {"limit": 1200, "slots": 1, "runs": [], "memory": 8192},
        "replay": {"limit": 1500, "slots": 20, "runs": [[s] for s in SEEDS], "memory": 4096},
        "gate": {"limit": 600, "slots": 1, "runs": [], "memory": 4096},
    }
    for i, (tasks, minutes, slots) in enumerate(
        zip(groups, (135, 75, 38, 52, 52, 52), (40, 40, 38, 24, 24, 24))
    ):
        packs = [[full_run(t, a, s) for t in tasks] for a in ARMS for s in SEEDS]
        parts[f"grid-{i}"] = {"limit": minutes * 60, "slots": slots, "runs": packs, "memory": 8192}
    parts["analysis"] = {"limit": 6 * 3600, "slots": 1, "runs": [], "memory": 16384}
    grids = [p for k, p in parts.items() if k.startswith("grid-")]
    keys = [key(r) for p in grids for pack in p["runs"] for r in pack]
    require(len(keys) == len(set(keys)) == 1120 and set(keys) == set(map(key, parent.assignments())), "scope")
    require(sum(p["slots"] for p in grids) <= 190, "concurrency")
    require(sum(reservation(p) for p in parts.values()) <= BUDGET * 3600, "grid bound")
    return parts


def dependencies(part, chain):
    if part == "analysis":
        return list(chain.values())
    return [chain[{"replay": "build", "gate": "replay"}.get(part, "gate")]]


def ledger(scheduler):
    state = prior.account(ROOT / "submissions", scheduler)
    require_budget(0, state, 0, BUDGET)
    return state


def guard():
    require(not STOP.exists() and not SUBMIT_STOP.exists(), "study STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")


def manifest(part, commit):
    return dict(
        **schedule()[part],
        part=part,
        commit=commit,
        registration=REGISTRATION,
        archives=[SOURCE, DIAGNOSTIC_SHA],
        build=digest(BUILD),
        budget=BUDGET,
        wrapper=digest(prior.JOB),
        sources={path.name: digest(path) for path in sorted(HERE.iterdir()) if path.suffix in (".py", ".sh")},
    )


def submit(part, commit, chain, scheduler):
    guard()
    names = list(schedule())
    require(
        list(chain) == names[: names.index(part)]
        and all(read(ROOT / "submissions" / f"{name}.json")["job"] == job for name, job in chain.items()),
        "fresh dependency chain",
    )
    info = manifest(part, commit)
    path = ROOT / "assignments" / f"{part}.json"
    receipt = ROOT / "submissions" / path.name
    require(not path.exists() and not receipt.exists(), "existing submission")
    atomic_json(path, info)
    name = f"tu-wmc-{part}-{uuid4().hex[:8]}"
    n = len(info["runs"])
    cmd = [
        "sbatch",
        "--parsable",
        "--partition=" + prior.PARTITION,
        "--cpus-per-task=1",
        "--no-requeue",
        "--job-name=" + name,
        "--time=" + str(info["limit"] // 60),
        "--mem=" + str(info["memory"]) + "M",
        "--chdir=" + str(REPO),
        "--output=" + str(ROOT / "logs/%A_%a.out"),
        "--error=" + str(ROOT / "logs/%A_%a.err"),
    ]
    if n:
        cmd.append(f"--array=0-{n - 1}%{info['slots']}")
    if part == "build":
        cmd.append("--hold")
    else:
        deps = dependencies(part, chain)
        cmd.extend(["--dependency=afterok:" + ":".join(map(str, deps)), "--kill-on-invalid-dep=yes"])
    sha = digest(path)
    cmd.extend([str(prior.JOB), str(Path(__file__).resolve()), str(path), sha])
    state = ledger(scheduler)
    require(not state["failed"], "failed allocation")
    seconds = reservation(info)
    bound = require_budget(0, state, seconds, BUDGET)
    quota = prior.grant(seconds, n or 1, scheduler)
    require(quota["account_tasks"] + (n or 1) <= SUBMIT_LIMIT, "account slots")
    require(load_plan(path, sha) == manifest(part, commit), "manifest drift")
    test = prior.admission(scheduler, cmd)
    guard()
    quota = prior.grant(seconds, n or 1, scheduler)
    require(quota["account_tasks"] + (n or 1) <= SUBMIT_LIMIT, "account slots after test-only")
    require(load_plan(path, sha) == manifest(part, commit), "manifest drift after test-only")
    evidence = {
        "job": None,
        "manifest": info,
        "command": cmd,
        "grant": quota,
        "prior": state,
        "test": test,
        "bound": bound,
    }
    atomic_json(receipt, evidence)
    try:
        job, response = scheduler.submit(cmd, prior.USER, name)
    except prior.SubmissionAbsent as error:
        atomic_json(receipt, dict(evidence, submission_state="not_accepted", error=str(error)))
        raise
    atomic_json(receipt, dict(evidence, job=job, response=response))
    print(part, job, "bound CPU-h", round(bound / 3600, 3), flush=True)
    return job


def start(commit):
    prior.pin(commit)
    require(not ROOT.exists(), "fresh study required")
    parts = schedule()
    ROOT.mkdir()
    try:
        guard()
        for folder in ("logs", "submissions", "assignments", "runs", "slurm-commands", "build", "replay"):
            (ROOT / folder).mkdir()
        scheduler = prior.Slurm(ROOT / "slurm-commands")
        seconds = sum(reservation(x) for x in parts.values())
        tasks = sum(len(x["runs"]) or 1 for x in parts.values())
        quota = prior.grant(seconds, tasks, scheduler)
        require(quota["account_tasks"] + tasks <= SUBMIT_LIMIT, "whole grid submission limit")
        project = subprocess.check_output(["lfs", "project", "-d", str(ROOT.resolve())], text=True).split()[0]
        atomic_json(
            ROOT / "preflight.json",
            {
                "seconds": seconds,
                "tasks": tasks,
                "grant": quota,
                "disk": subprocess.check_output(["lfs", "quota", "-p", project, "/lustre/pd03"], text=True),
            },
        )
        chain = {}
        for part in parts:
            chain[part] = submit(part, commit, chain, scheduler)
        guard()
        scheduler.release(chain["build"], prior.USER)
    except BaseException as error:
        stop_phase(SUBMIT_STOP, {"operation": "submit", "error": str(error)})
        raise


def binary_identity(commit):
    build = read(BINARY.parent / "binary.json")
    require(build == {"commit": commit, "sha256": digest(BINARY)}, "measuring binary identity")
    return build


def measure(run, binary, allocation, deadline):
    guard()
    folder = ROOT / "runs" / key(run)
    folder.mkdir()
    job = os.environ["SLURM_JOB_ID"]
    cmd = [str(BINARY), json.dumps(run, separators=(",", ":")), str(folder)]
    atomic_json(folder / "intent.json", {"run": run, "job": job, "command": cmd, "allocation": allocation})
    usage = prior.process(cmd, folder, deadline - time.monotonic(), STOP)
    results = reduce_run(folder, run, binary["commit"])
    decisions = folder / "decisions.jsonl"
    raw = digest(decisions)
    subprocess.run(["zstd", "-q", "-T1", "-3", str(decisions)], check=True)
    compressed = decisions.with_suffix(".jsonl.zst")
    with subprocess.Popen(["zstd", "-qdc", str(compressed)], stdout=subprocess.PIPE) as z:
        subprocess.run(["cmp", "-", str(decisions)], stdin=z.stdout, check=True)
        require(z.wait() == 0, "compressed decisions")
    decisions.unlink()
    atomic_json(
        folder / "receipt.json",
        {
            "run": run,
            "job": job,
            "binary": binary,
            "results": results,
            "usage": usage,
            "measurements": digest(folder / "measurements.jsonl"),
            "decisions": raw,
            "compressed": digest(compressed),
        },
    )


def worker(path, sha):
    guard()
    info = load_plan(path, sha)
    part, commit = info["part"], info["commit"]
    prior.pin(commit)
    require(path == ROOT / "assignments" / f"{part}.json" and info == manifest(part, commit), "manifest")
    scheduler = prior.Slurm(ROOT / "slurm-commands")
    index, allocation, seconds = prior.verify_allocation(info, len(info["runs"]), info["memory"], scheduler)
    require(
        os.environ["SLURM_JOB_PARTITION"] == prior.PARTITION
        and prior.EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "compute node",
    )
    if part == "build":
        subprocess.run(["bash", str(BUILD), str(REPO), commit], check=True)
        shutil.copy2(REPO / "target/x86_64-unknown-linux-musl/release" / STUDY.name, BINARY)
        atomic_json(BINARY.parent / "binary.json", {"commit": commit, "sha256": digest(BINARY)})
    elif part == "replay":
        replay_seed(info["runs"][index][0])
    elif part == "gate":
        replay_gate()
    elif part == "analysis":
        from summaries import generate

        state = ledger(scheduler)
        require(
            not state["failed"] and set(state["pending"]) == {os.environ["SLURM_JOB_ID"]},
            "analysis dependency",
        )
        atomic_json(ROOT / "accounting.json", state)
        generate(ROOT / "tables", binary_identity(commit), state)
        guard()
        sha = seal(ROOT)
        atomic_json(ROOT / "copy-verification.json", verify(ROOT / "delivery", sha))
    else:
        require(len(read(ROOT / "reproduction.json")) == 72, "archive gate")
        binary = binary_identity(commit)
        deadline = time.monotonic() + seconds
        for run in info["runs"][index]:
            measure(run, binary, allocation, deadline)


def status():
    state = ledger(prior.Slurm(ROOT / "slurm-commands"))
    if not state["pending"]:
        atomic_json(ROOT / "final-accounting.json", state)
    for k in ("spent_seconds", "reserved_seconds", "pending", "failed"):
        print(k, len(state[k]) if isinstance(state[k], list) else state[k])
    if STOP.exists():
        print(STOP.read_text())
    if SUBMIT_STOP.exists():
        print(SUBMIT_STOP.read_text())


def main(args):
    if len(args) == 2 and args[0] == "start":
        start(args[1])
    elif args == ["status"]:
        status()
    elif args == ["plan"]:
        print(json.dumps(schedule(), indent=2))
    elif len(args) == 3 and args[0] == "worker":
        _, path, sha = args
        try:
            worker(Path(path), sha)
        except BaseException as error:
            if not SUBMIT_STOP.exists():
                stop_phase(
                    STOP, {"operation": str(path), "error": str(error), "job": os.environ.get("SLURM_JOB_ID")}
                )
            raise
    else:
        raise SystemExit("launch.py [start COMMIT | status | plan]")


if __name__ == "__main__":
    main(sys.argv[1:])
