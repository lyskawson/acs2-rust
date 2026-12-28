import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from design import (
    HERE,
    REPO,
    ROOT,
    REGISTRATION,
    archive_commit,
    command,
    digest,
    identity,
    key,
    read_rows,
    references,
    require,
    runs,
    validate,
)
from continuation import (
    BUILD_ID,
    OLD_LEDGER,
    compare_prefix,
    merge_ledger,
    prior_charge,
    retries,
    validate_grid,
    verify_stopped,
)
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase

sys.path.append(str(HERE.parent / "trajectory-utility-greedy-share"))
from pilot import BUILD, EXPECTED_CPU, JOB, PARTITION, USER, account, grant, pin, process, verify_allocation
from slurm_commands import Slurm, command_failed

import replication

STAGE2 = False
BINARY = ROOT / "build/acs2-measure"
RESUMED = (ROOT / "STOP.json").exists()
WORK = ROOT / "continuation" if RESUMED else ROOT
STOP = WORK / "STOP.json"
SUBMIT_STOP = WORK / "SUBMIT-STOP.json"
BUDGET = 120
SUB = WORK / "submissions"
SINGLE = ("build", "analysis", "pack")
LIMITS = dict(build=1800, identity=600, list=9000, scout=600, analysis=7200, pack=3600)


def read(path):
    return json.loads(path.read_bytes())


class SubmissionStopped(ValueError):
    pass


def guard():
    require(not STOP.exists(), "measurement STOP")
    if SUBMIT_STOP.exists():
        raise SubmissionStopped("submission STOP")
    require(ROOT.resolve().is_relative_to(Path("/lustre/pd03")), "Lustre required")


def pack(costs, count=152):
    bins = [[] for _ in range(count)]
    totals = [0.0] * count
    for r in sorted(runs("grid"), key=lambda r: -costs[r["task"], r["agent"], r["alpha"]]):
        i = min(range(count), key=totals.__getitem__)
        bins[i].append(r)
        totals[i] += costs[r["task"], r["agent"], r["alpha"]]
    return bins, 60 * math.ceil((1.8 * max(totals) + 120) / 60)


def layout(part):
    if STAGE2:
        return replication.layout(part)
    if part == "retry":
        return [[r] for r in retries()], 18000
    if part in SINGLE:
        return [], LIMITS[part]
    if part == "grid":
        costs = {}
        for r in runs("scout"):
            receipt = read(ROOT / "scout" / key(r) / "receipt.json")
            require(receipt["run"] == r, "wrong scout")
            costs[r["task"], r["agent"], r["alpha"]] = receipt["seconds"] + 0.5
        return pack(costs)
    items = runs(part)
    if part == "scout":
        return [items[i : i + 8] for i in range(0, len(items), 8)], LIMITS[part]
    return [[r] for r in items], LIMITS[part]


def manifest(part, commit):
    bins, limit = layout(part)
    return dict(
        part=part,
        commit=commit,
        registration=REGISTRATION,
        limit=limit,
        memory=16384 if part == "results" else 8192 if part in SINGLE or part in replication.SERVICES else 2048,
        **(dict(plan=replication.PLAN_SHA, measurement=BUILD_ID, budget=BUDGET) if STAGE2 else {}),
        runs=bins,
        wrapper=digest(JOB),
        build=digest(BUILD),
        driver=digest(Path(__file__)),
    )


def admission(scheduler, cmd):
    for attempt in range(3):
        receipt = scheduler.action(["sbatch", "--test-only", *cmd[1:]])
        if not command_failed(receipt):
            return receipt
        if attempt < 2:
            time.sleep(60)
    raise RuntimeError(f"sbatch --test-only failed three times: {receipt}")


def submit(part, commit, dependencies, scheduler):
    guard()
    require(not STAGE2 or not dependencies, "no cross-submission dependencies")
    item = manifest(part, commit)
    if RESUMED and part == "grid":
        validate_grid(ROOT, item)
    path = WORK / "assignments" / (part + ".json")
    receipt = SUB / path.name
    require(not path.exists() and not receipt.exists(), "duplicate submission")
    atomic_json(path, item)
    name = "tu-gvb-" + part + "-" + uuid4().hex[:8]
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
        "--output=" + str(WORK / "logs/%A_%a.out"),
        "--error=" + str(WORK / "logs/%A_%a.err"),
    ]
    n = len(item["runs"])
    if n:
        cmd.append(f"--array=0-{n - 1}%{min(n, 160)}")
    if dependencies:
        cmd.extend(["--dependency=afterok:" + ":".join(map(str, dependencies)), "--kill-on-invalid-dep=yes"])
    if part == "build":
        cmd.append("--hold")
    cmd.extend([str(JOB), str(Path(__file__).resolve()), str(path), digest(path)])
    require(item == manifest(part, commit), "manifest drift")
    state = ledger(scheduler)
    require(not state["failed"], "prior failure")
    charge = max(1, n) * item["limit"]
    bound = require_budget(0, state, charge, BUDGET)
    quota = grant(charge, max(1, n), scheduler)
    require(quota["account_tasks"] + max(1, n) <= 484, "account slots")
    test = admission(scheduler, cmd)
    evidence = dict(job=None, manifest=item, command=cmd, grant=quota, prior=state, test=test, bound=bound)
    guard()
    atomic_json(receipt, evidence)
    job, response = scheduler.submit(cmd, USER, name)
    atomic_json(receipt, dict(evidence, job=job, response=response))
    print(part, job, "allocation bound", bound / 3600, flush=True)
    return job


def check_run(r, current, commit):
    e = references()[r["task"], r["agent"], r["seed"]]
    original = read_rows(e["source"], e["sha256"])[:4]
    recorded = archive_commit(r["task"], r["agent"])
    result = identity(current, original, commit, recorded)
    return dict(result, source=e["source"], sha256=e["sha256"], pairs=r["pairs"])


def worker(path, sha):
    guard()
    data = load_plan(path, sha)
    part, commit = data["part"], data["commit"]
    pin(commit)
    require(
        path == WORK / "assignments" / (part + ".json") and data == manifest(part, commit),
        "assignment differs",
    )
    scheduler = Slurm(WORK / "slurm-commands")
    i, allocation, remaining = verify_allocation(data, len(data["runs"]), data["memory"], scheduler)
    deadline = time.monotonic() + remaining
    require(
        os.environ["SLURM_JOB_PARTITION"] == PARTITION and EXPECTED_CPU in Path("/proc/cpuinfo").read_text(),
        "node",
    )
    if STAGE2:
        require(read(ROOT / "build/binary.json") == BUILD_ID and digest(BINARY) == BUILD_ID["sha256"], "binary")
        if part in replication.SERVICES:
            replication.service(part, ROOT, WORK)
        else:
            measure_pack(data["runs"][i], "list", WORK, allocation, deadline, BUILD_ID, commit)
        return
    if part == "build":
        subprocess.run(["bash", str(BUILD), str(REPO), commit], check=True)
        shutil.copy2(REPO / "target/x86_64-unknown-linux-musl/release/acs2-measure", BINARY)
        atomic_json(ROOT / "build/binary.json", dict(commit=commit, sha256=digest(BINARY)))
        return
    binary = read(ROOT / "build/binary.json")
    require(binary["sha256"] == digest(BINARY), "binary checksum")
    if part == "pack":
        from delivery import seal

        seal(ROOT)
        return
    if part == "analysis":
        from analysis import regenerate

        regenerate(ROOT, ROOT / "tables")
        regenerate(ROOT, ROOT / "repeat")
        require(
            {p.name: digest(p) for p in (ROOT / "tables").iterdir()}
            == {p.name: digest(p) for p in (ROOT / "repeat").iterdir()},
            "regeneration differs",
        )
        return
    if RESUMED:
        require(binary == BUILD_ID and part in ("grid", "retry"), "recovery measurement")
    else:
        require(binary["commit"] == commit, "build commit")
    measure_pack(data["runs"][i], part, ROOT, allocation, deadline, binary, commit)


def measure_pack(batch, part, root, allocation, deadline, binary, commit):
    for r in batch:
        guard()
        started = time.monotonic()
        attempt = root / part / key(r)
        attempt.mkdir()
        out = attempt / "rows.jsonl"
        args = command(BINARY, r, out)
        atomic_json(
            attempt / "intent.json",
            dict(run=r, command=args, allocation=allocation, job=os.environ["SLURM_JOB_ID"]),
        )
        guard()
        usage = process(args, attempt, deadline - time.monotonic(), STOP)
        atomic_json(attempt / "resources.json", usage)
        sha = digest(out)
        rows = read_rows(out, sha)
        if part == "identity":
            atomic_json(attempt / "identity.json", check_run(r, rows, commit))
        validate(rows, r, binary["commit"], prefix=part == "identity")
        if part == "retry":
            atomic_json(attempt / "prefix-identity.json", compare_prefix(ROOT, r, rows))
        require(all(row["cpu_model"] == EXPECTED_CPU for row in rows), "hardware")
        atomic_json(
            attempt / "receipt.json",
            dict(
                run=r,
                sha256=sha,
                usage=usage,
                seconds=time.monotonic() - started,
                job=os.environ["SLURM_JOB_ID"],
                binary=binary,
            ),
        )


def ledger(scheduler):
    state = account(SUB, scheduler)
    if STAGE2:
        return replication.cumulative(ROOT, state)
    if not RESUMED:
        return state
    stopped = load_plan(ROOT / "accounting.json", OLD_LEDGER)
    prior_charge(stopped, account(ROOT / "submissions", scheduler))
    return merge_ledger(stopped, state)


def status(scheduler):
    state = ledger(scheduler)
    require_budget(0, state, 0, BUDGET)
    target = "final-accounting.json" if ((WORK if STAGE2 else ROOT) / "delivery").exists() else "accounting.json"
    atomic_json(WORK / target, state)
    print({k: len(v) if isinstance(v, list) else v for k, v in state.items() if not k.endswith("raw")})
    if state["failed"]:
        stop_phase(SUBMIT_STOP, dict(failed=state["failed"]))
    return state


def replicate(action, commit):
    if action == "verify":
        WORK.mkdir()
        for folder in ("logs", "submissions", "assignments", "slurm-commands", "list"):
            (WORK / folder).mkdir()
    pin(commit)
    require(WORK.is_dir(), "missing preflight")
    scheduler = Slurm(WORK / "slurm-commands")
    if action == "status":
        status(scheduler)
        return
    guard()
    require(read(ROOT / "build/binary.json") == BUILD_ID and digest(BINARY) == BUILD_ID["sha256"], "binary")
    state = status(scheduler)
    require(not state["pending"] and not state["failed"], "incomplete allocations")
    parts = replication.groups()
    required = {
        "verify": set(),
        "grid": {"verify"},
        "archive": {"verify", *parts},
        "results": {"verify", *parts, "archive"},
    }[action]
    require({p.stem for p in SUB.glob("*.json")} == required, "prior submissions")
    if action != "verify":
        replication.registered_tables(ROOT, WORK / "preflight")
    if action == "grid":
        require(not any((WORK / "list").iterdir()), "existing attempts")
        require_budget(0, state, sum(len(b) * n for b, n in parts.values()), BUDGET)
        for part in parts:
            submit(part, commit, [], scheduler)
    else:
        submit(action, commit, [], scheduler)


def dispatch(action, commit):
    pin(commit)
    if action == "resume":
        require(RESUMED and not WORK.exists(), "continuation already created or STOP absent")
        verify_stopped(ROOT)
        require(not any((ROOT / "grid").iterdir()), "unexpected grid attempts")
        WORK.mkdir()
        for folder in ("logs", "submissions", "assignments", "slurm-commands"):
            (WORK / folder).mkdir()
        (ROOT / "retry").mkdir()
    if action == "pilot":
        ROOT.mkdir()
        for folder in (
            "logs",
            "submissions",
            "assignments",
            "build",
            "identity",
            "list",
            "scout",
            "grid",
            "slurm-commands",
        ):
            (ROOT / folder).mkdir()
    scheduler = Slurm(WORK / "slurm-commands")
    if action == "status":
        status(scheduler)
        return
    guard()
    if action == "resume":
        state = status(scheduler)
        require(not state["pending"] and not state["failed"], "pending attempts")
        validate_grid(ROOT, manifest("grid", commit))
        submit("retry", commit, [], scheduler)
        submit("grid", commit, [], scheduler)
    elif action == "pilot":
        references()
        project = subprocess.check_output(["lfs", "project", "-d", str(ROOT.resolve())], text=True).split()[0]
        atomic_json(
            ROOT / "disk.json",
            dict(quota=subprocess.check_output(["lfs", "quota", "-p", project, "/lustre/pd03"], text=True)),
        )
        build = submit("build", commit, [], scheduler)
        check = submit("identity", commit, [build], scheduler)
        submit("list", commit, [check], scheduler)
        submit("scout", commit, [check], scheduler)
        scheduler.release(build, USER)
    else:
        require(action in ("grid", "analysis", "pack"), "unregistered submission")
        state = status(scheduler)
        needed = (
            ["build", "identity", "scout"]
            if action == "grid"
            else ["build", "identity", "scout", "list", "grid"]
        )
        if RESUMED:
            require(action in ("analysis", "pack"), "no separate repeat of the resumed grid")
            needed = ["retry", "grid"]
        if action == "pack":
            needed.append("analysis")
        jobs = [read(SUB / (p + ".json"))["job"] for p in needed]
        require(
            not state["failed"] and not any(int(j.split("_")[0]) in jobs for j in state["pending"]),
            "gate incomplete",
        )
        if action == "grid":
            require(read(ROOT / "build/binary.json")["commit"] == commit, "same binary required")
        submit(action, commit, [], scheduler)


def main(args):
    global STAGE2, WORK, SUB, STOP, SUBMIT_STOP
    if args[:1] == ["stage2"] or (
        args[:1] == ["worker"] and len(args) > 1 and Path(args[1]).parent == ROOT / "stage2/assignments"
    ):
        STAGE2 = True
        WORK = ROOT / "stage2"
        SUB = WORK / "submissions"
        STOP = WORK / "STOP.json"
        SUBMIT_STOP = WORK / "SUBMIT-STOP.json"
    measuring = args[:1] == ["worker"]
    try:
        if measuring:
            worker(Path(args[1]), args[2])
        elif STAGE2:
            replicate(*args[1:])
        else:
            dispatch(*args)
    except SubmissionStopped:
        raise
    except BaseException as error:
        path = STOP if measuring else SUBMIT_STOP
        if WORK.exists() and not path.exists():
            stop_phase(path, dict(error=str(error), args=args))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
