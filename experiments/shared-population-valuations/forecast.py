import csv
import json
import math
from collections import defaultdict

from protocols import CONFIG, ARMS, NAMES, HERE, REGISTRATION, SEEDS, digest, require
from design import csv_rows, ROOT as BASELINES

COSTS = "a6c37c4c8cccfa41d7ae8f5de162c37250f766c702b4275b22783d16a229c3ba"


def forecasts(pilot):
    rows = csv_rows(BASELINES / "tables/run-costs.csv", COSTS)
    costs = {
        (x["task"], x["agent"], int(x["seed"])): float(x["allocation_seconds"])
        for x in rows
        if x["agent"] in ARMS.values()
    }
    require(len(costs) == 1120, "archive allocation coverage")
    for t, c in CONFIG.items():
        for arm, a in ARMS.items():
            elapsed = pilot[t, arm]
            base = costs[t, a, 42]
            estimated = [elapsed * costs[t, a, s] / base for s in SEEDS[1:]]
            limit = seconds(max([elapsed] + estimated))
            for s, value in zip(SEEDS[1:], estimated):
                yield dict(
                    task=t,
                    maze=NAMES[t],
                    group=c["group"],
                    arm=arm,
                    seed=s,
                    cap=c["cap"],
                    pilot=elapsed,
                    reference_pilot=base,
                    reference=costs[t, a, s],
                    forecast=value,
                    limit_seconds=limit,
                )


def seconds(value):
    return 60 * math.ceil((1.80 * value + 120) / 60)


def from_forecast(path, build):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1064 and digest(HERE / "registration.md") == REGISTRATION, "forecast coverage")
    groups = defaultdict(list)
    for x in rows:
        t = x["task"]
        c = CONFIG[t]
        require(x["maze"] == NAMES[t] and x["group"] == c["group"] and int(x["cap"]) == c["cap"], "maze")
        groups[t, x["arm"]].append(x)
    require(set(groups) == {(t, a) for t in CONFIG for a in ARMS}, "arms")
    jobs = []
    for (task, arm), group in groups.items():
        seeds = [int(x["seed"]) for x in group]
        require(seeds == list(SEEDS[1:]), "forecast seeds")
        base = float(group[0]["reference_pilot"])
        pilot = int(group[0]["pilot"])
        forecasts = [pilot * float(x["reference"]) / base for x in group]
        limit = seconds(max([pilot] + forecasts))
        require(
            all(
                int(x["limit_seconds"]) == limit
                and float(x["forecast"]) == f
                and int(x["pilot"]) == pilot
                and float(x["reference_pilot"]) == base
                and f > 0
                for x, f in zip(group, forecasts)
            ),
            "forecast or limit",
        )
        width = 1 if task in ("mazee1_alcs", "mazee2_alcs", "mazee3_alcs") else 5
        for i in range(0, len(seeds), width):
            batch = seeds[i : i + width]
            jobs.append(dict(task=task, arm=arm, seeds=batch, limit_seconds=len(batch) * limit))
    require(len(jobs) <= 460, "account packing")
    return dict(
        study=HERE.name,
        registration=REGISTRATION,
        measurement=build,
        status="pending approval",
        approved_cpu_hours=None,
        runs=len(rows),
        tasks=len(jobs),
        forecast_sha256=digest(path),
        reference_costs_sha256=COSTS,
        forecast_seconds=math.fsum(float(x["forecast"]) for x in rows),
        reservation_seconds=sum(x["limit_seconds"] for x in jobs),
        partition="lem-cpu-normal",
        cpus_per_task=1,
        memory_mib=4096,
        max_concurrent=190,
        packs=jobs,
    )


def encode(plan):
    return (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
