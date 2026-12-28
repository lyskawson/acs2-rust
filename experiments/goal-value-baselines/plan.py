import json
import math
from pathlib import Path

from continuation import BUILD_ID
from design import CONFIG, HERE, NAMES, REGISTRATION, SEEDS, SVL, csv_rows, digest, require

PLAN = HERE / "plan.json"


def jobs(limits):
    require(set(limits) == set(CONFIG), "plan coverage")
    result = []
    for t in CONFIG:
        limit = limits[t]
        require(type(limit) is int and limit > 0 and limit % 60 == 0, "whole minutes")
        width = 1 if limit > 600 else 4
        for start in range(1, len(SEEDS), width):
            seeds = SEEDS[start : start + width]
            result.append(dict(task=t, seeds=list(seeds), limit_seconds=len(seeds) * limit))
    return result


def build(sha, limits, forecast_seconds):
    packs = jobs(limits)
    require(digest(HERE / "registration.md") == REGISTRATION, "registration")
    return dict(
        study=HERE.name,
        status="pending approval",
        approved_cpu_hours=None,
        agent=SVL,
        measurement=BUILD_ID,
        registration=REGISTRATION,
        forecast_sha256=sha,
        forecast_seconds=forecast_seconds,
        method="Scale pilot allocation by paired archived allocation ratios. Use the higher of pilot and maximum prediction, multiply by 1.80, add 120 seconds and round up to minutes.",
        seeds=list(SEEDS[1:]),
        per_pair=True,
        second_test_cap=100,
        partition="lem-cpu-normal",
        cpus_per_task=1,
        memory_mib=2048,
        run_count=sum(len(p["seeds"]) for p in packs),
        pack_count=len(packs),
        reservation_seconds=sum(p["limit_seconds"] for p in packs),
        limit_seconds_per_run=limits,
        packs=packs,
    )


def from_forecast(path):
    sha = digest(path)
    rows = csv_rows(path, sha)
    expect = {(t, s) for t in CONFIG for s in SEEDS[1:]}
    limits = {}
    for x in rows:
        t = x["task"]
        c = CONFIG[t]
        pair = t, int(x["seed"])
        require(
            pair in expect
            and x["agent"] == SVL
            and x["maze"] == NAMES[t]
            and x["group"] == c["group"]
            and int(x["cap"]) == c["cap"]
            and int(x["test_cap"]) == 100
            and x["pairs"] == "True"
            and list(map(int, x["targets"].split("|"))) == c["targets"],
            "forecast identity",
        )
        expect.remove(pair)
        limit = int(x["limit_seconds"])
        require(limits.setdefault(t, limit) == limit, "inconsistent forecast")
    require(not expect, "missing run")
    for t in CONFIG:
        peak = max(
            max(float(x["forecast_seconds"]), float(x["pilot_seconds"])) for x in rows if x["task"] == t
        )
        require(limits[t] == 60 * math.ceil((1.8 * peak + 120) / 60), "time margin")
    return build(sha, limits, round(math.fsum(float(x["forecast_seconds"]) for x in rows), 3))


def encode(plan):
    return (json.dumps(plan, indent=2) + "\n").encode()


if __name__ == "__main__":
    import sys

    require(encode(from_forecast(Path(sys.argv[1]))) == PLAN.read_bytes(), "registered plan mismatch")
